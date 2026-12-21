import os
import unittest
from unittest import mock
from unittest.mock import MagicMock, patch

import botocore.exceptions
import pandas as pd
import requests

from dataprofiler.data_readers.csv_data import CSVData
from dataprofiler.data_readers.data import Data
from dataprofiler.data_readers.text_data import TextData

test_root_path = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))


class TestDataReadingWriting(unittest.TestCase):
    def test_read_data(self):
        """Ensure error logs for trying to save empty data."""
        data_types = ["csv", "json", "parquet", "text"]
        none_types = [pd.DataFrame(), pd.DataFrame(), "", ""]
        for data_type, none_type in zip(data_types, none_types):
            Data(data=none_type, data_type=data_type)


class TestDataReadFromURL(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_dir = os.path.join(test_root_path, "data")
        cls.input_file_names = [
            dict(
                path=os.path.join(test_dir, "csv/diamonds.csv"),
                count=53940,
                delimiter=",",
                has_header=[0],
                num_columns=10,
                encoding="utf-8",
                data_type="csv",
            ),
            dict(
                path=os.path.join(test_dir, "avro/users.avro"),
                count=4,
                data_type="avro",
            ),
            dict(
                path=os.path.join(test_dir, "json/iris-utf-16.json"),
                encoding="utf-16",
                count=150,
                data_type="json",
            ),
            dict(
                path=os.path.join(test_dir, "parquet/iris.parq"),
                count=150,
                data_type="parquet",
            ),
            dict(
                path=os.path.join(test_dir, "txt/code.txt"), count=150, data_type="text"
            ),
        ]

    @mock.patch("requests.get")
    def test_read_from_url(self, mock_request_get):
        """Ensure error logs for trying to save empty data."""

        def chunk_file(filepath, c_size):
            with open(filepath, "rb") as fp:
                bytes = fp.read(c_size)
                while bytes != b"":
                    yield bytes
                    bytes = fp.read(c_size)

        for input_file in self.input_file_names:
            mock_request_get.return_value.__enter__.return_value.iter_content.side_effect = lambda chunk_size: chunk_file(
                input_file["path"], chunk_size
            )

            # stub URL, the line above replaces the content requests.get will see
            data_obj = Data("https://test.com")
            self.assertEqual(data_obj.data_type, input_file["data_type"])

    @mock.patch("requests.get")
    def test_read_url_content_overflow(self, mock_request_get):
        # assumed chunk size
        c_size = 8192
        max_allows_file_size = 1024**3  # 1GB

        try:
            # mock the iter_content to return just under 1GB so no error raises
            mock_request_get.return_value.__enter__.return_value.iter_content.return_value = [
                b"test"
            ] * (
                int(max_allows_file_size) // c_size
            )

            # stub URL, the line above replaces the content requests.get will see
            data_obj = Data("https://test.com")

        except ValueError:
            self.fail("URL string unexpected overflow error.")

        # mock the iter_content to return up to 1GB + so error raises
        mock_request_get.return_value.__enter__.return_value.iter_content.return_value = [
            b"test"
        ] * (
            int(max_allows_file_size) // c_size + 1
        )

        with self.assertRaisesRegex(
            ValueError, "The downloaded file from the url may not be larger than 1GB"
        ):

            # stub URL, mock_request_get  replaces the content requests.get will see
            data_obj = Data("https://test.com")

    @mock.patch("requests.get")
    def test_read_url_header_overflow(self, mock_request_get):
        # assumed chunk size
        c_size = 8192
        max_allows_file_size = 1024**3  # 1GB

        # set valid content length size
        content_length = 5000
        mock_request_get.return_value.__enter__.return_value.headers = {
            "Content-length": content_length
        }

        try:
            # mock the iter_content to return just under 1GB so no error raises
            mock_request_get.return_value.__enter__.return_value.iter_content.return_value = [
                b"test"
            ] * (
                int(content_length) // c_size
            )

            # stub URL, the line above replaces the content requests.get will see
            data_obj = Data("https://test.com")

        except ValueError:
            self.fail("URL string unexpected overflow error.")

        # make content length an invalid size
        content_length = max_allows_file_size + 1
        mock_request_get.return_value.__enter__.return_value.headers = {
            "Content-length": content_length
        }

        with self.assertRaisesRegex(
            ValueError, "The downloaded file from the url may not be larger than 1GB"
        ):
            # stub URL, mock_request_get replaces the content requests.get will see
            data_obj = Data("https://test.com")

    @mock.patch("requests.get")
    def test_read_url_verify_ssl(self, mock_request_get):
        mock_request_get.side_effect = requests.exceptions.SSLError()

        with self.assertRaises(
            RuntimeError,
            msg="The URL given has an untrusted "
            "SSL certificate. Although highly discouraged, "
            "you can proceed with reading the data by setting"
            " 'verify_url' to False in options (i.e. options"
            "=dict(verify_url=False)).",
        ):
            data_obj = Data("https://test.com")

    @patch("boto3.client")
    @patch(
        "os.environ",
        {
            "AWS_ACCESS_KEY_ID": "<YOUR_ACCESS_KEY>",
            "AWS_SECRET_ACCESS_KEY": "<YOUR_SECRET_KEY>",
        },
    )
    def test_read_s3_uri(self, mock_boto3_client):
        region_name = "us-east-1"

        # Create a custom mock response
        custom_response = {"Body": MagicMock()}
        custom_response["Body"].read.return_value = b"Test S3 content"

        # Mock the behavior of the S3 client to return the custom response
        mock_boto3_client.return_value.get_object.return_value = custom_response
        data_obj = Data("s3a://my-bucket/my_file.txt")

        self.assertEqual(type(data_obj), TextData)

        mock_boto3_client.assert_called_with(
            "s3",
            aws_access_key_id="<YOUR_ACCESS_KEY>",
            aws_secret_access_key="<YOUR_SECRET_KEY>",
            aws_session_token=None,
            region_name=region_name,
            endpoint_url=None,
        )

    @patch("boto3.client")
    @patch(
        "os.environ",
        {
            "AWS_ACCESS_KEY_ID": "<YOUR_ACCESS_KEY>",
            "AWS_SECRET_ACCESS_KEY": "<YOUR_SECRET_KEY>",
        },
    )
    def test_read_s3_uri_with_custom_endpoint(self, mock_boto3_client):
        # S3-compatible storage (e.g. IBM Cloud Object Storage) via endpoint_url
        endpoint_url = "https://s3.example.invalid"

        custom_response = {"Body": MagicMock()}
        custom_response["Body"].read.return_value = (
            b"id,name,balance\n1,a,10.5\n2,b,20.0\n3,c,30.25\n4,d,40.0\n"
        )
        mock_boto3_client.return_value.get_object.return_value = custom_response

        data_obj = Data(
            "s3://my-bucket/my_file.csv",
            options={"storage_options": {"endpoint_url": endpoint_url}},
        )

        self.assertEqual(type(data_obj), CSVData)
        mock_boto3_client.assert_called_with(
            "s3",
            aws_access_key_id="<YOUR_ACCESS_KEY>",
            aws_secret_access_key="<YOUR_SECRET_KEY>",
            aws_session_token=None,
            region_name="us-east-1",
            endpoint_url=endpoint_url,
        )
        mock_boto3_client.return_value.get_object.assert_called_with(
            Bucket="my-bucket", Key="my_file.csv"
        )

    @patch("boto3.client")
    @patch("os.environ", {})
    def test_read_s3_uri_reuses_options_dict(self, mock_boto3_client):
        # Regression: Data() must not mutate the caller's options dict, so the
        # same options (with storage_options) can be reused across reads.
        storage_options = {
            "aws_access_key_id": "<YOUR_ACCESS_KEY>",
            "aws_secret_access_key": "<YOUR_SECRET_KEY>",
            "region_name": "us-south",
            "endpoint_url": "https://s3.example.invalid",
        }
        options = {"storage_options": storage_options}

        def make_response():
            response = {"Body": MagicMock()}
            response["Body"].read.return_value = b"id,name\n1,a\n2,b\n3,c\n4,d\n"
            return response

        mock_boto3_client.return_value.get_object.side_effect = [
            make_response(),
            make_response(),
        ]

        first = Data("s3://my-bucket/my_file.csv", options=options)
        second = Data("s3://my-bucket/my_file.csv", options=options)

        self.assertEqual(type(first), CSVData)
        self.assertEqual(type(second), CSVData)
        self.assertEqual(options, {"storage_options": storage_options})
        self.assertEqual(mock_boto3_client.call_count, 2)
        for call in mock_boto3_client.call_args_list:
            self.assertEqual(call.kwargs["endpoint_url"], "https://s3.example.invalid")
            self.assertEqual(call.kwargs["aws_access_key_id"], "<YOUR_ACCESS_KEY>")
            self.assertEqual(call.kwargs["region_name"], "us-south")

    @patch("boto3.client")
    @patch("os.environ", {})
    def test_read_s3_uri_with_hmac_region_and_endpoint_in_storage_options(
        self, mock_boto3_client
    ):
        # HMAC keys, region and custom endpoint all supplied via storage_options
        response = {"Body": MagicMock()}
        response["Body"].read.return_value = b"id,name\n1,a\n2,b\n3,c\n4,d\n"
        mock_boto3_client.return_value.get_object.return_value = response

        data_obj = Data(
            "s3://my-bucket/folder/my_file.csv",
            options={
                "storage_options": {
                    "aws_access_key_id": "<YOUR_ACCESS_KEY>",
                    "aws_secret_access_key": "<YOUR_SECRET_KEY>",
                    "region_name": "us-south",
                    "endpoint_url": "https://s3.example.invalid",
                }
            },
        )

        self.assertEqual(type(data_obj), CSVData)
        mock_boto3_client.assert_called_once_with(
            "s3",
            aws_access_key_id="<YOUR_ACCESS_KEY>",
            aws_secret_access_key="<YOUR_SECRET_KEY>",
            aws_session_token=None,
            region_name="us-south",
            endpoint_url="https://s3.example.invalid",
        )
        mock_boto3_client.return_value.get_object.assert_called_once_with(
            Bucket="my-bucket", Key="folder/my_file.csv"
        )

    @patch("boto3.client")
    def test_read_s3_uri_get_object_errors_propagate(self, mock_boto3_client):
        errors = [
            botocore.exceptions.ClientError(
                {"Error": {"Code": "AccessDenied", "Message": "Access Denied"}},
                "GetObject",
            ),
            botocore.exceptions.ClientError(
                {"Error": {"Code": "NoSuchBucket", "Message": "No such bucket"}},
                "GetObject",
            ),
            botocore.exceptions.EndpointConnectionError(
                endpoint_url="https://s3.example.invalid"
            ),
            botocore.exceptions.NoCredentialsError(),
        ]
        storage_options = {
            "aws_access_key_id": "<YOUR_ACCESS_KEY>",
            "aws_secret_access_key": "<YOUR_SECRET_KEY>",
            "endpoint_url": "https://s3.example.invalid",
        }

        for error in errors:
            with self.subTest(error=type(error).__name__):
                mock_boto3_client.return_value.get_object.side_effect = error
                with self.assertRaises(type(error)):
                    Data(
                        "s3://my-bucket/my_file.csv",
                        options={"storage_options": storage_options},
                    )


if __name__ == "__main__":
    unittest.main()
