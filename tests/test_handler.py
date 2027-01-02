import asyncio
import unittest
from unittest.mock import patch, MagicMock
import sys
import os
import io
import json
import base64
import tempfile
import threading
import time
from contextlib import redirect_stdout

import requests
import websocket
from botocore.awsrequest import AWSResponse

# handler.py lives at the repository root; it imports network_volume as a
# sibling module (both are copied to / in the Docker image), which lives in
# src/ in the repository — so both directories must be importable.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))
sys.path.insert(0, _REPO_ROOT)
import handler


def _make_object_info():
    """A minimal /object_info payload covering the loaders under test."""
    return {
        "CheckpointLoaderSimple": {
            "input": {
                "required": {
                    "ckpt_name": [
                        ["sd_xl_base_1.0.safetensors", "subdir/anime_v2.safetensors"],
                        {},
                    ]
                }
            }
        },
        "LoraLoader": {
            "input": {
                "required": {
                    "lora_name": [["detail_tweaker.safetensors"], {}],
                    "model": ["MODEL"],
                    "clip": ["CLIP"],
                }
            }
        },
        "VAELoader": {
            "input": {"required": {"vae_name": [["sdxl_vae.safetensors"], {}]}}
        },
        "DualCLIPLoader": {
            "input": {
                "required": {
                    "clip_name1": [["clip_l.safetensors"], {}],
                    "clip_name2": [["t5xxl_fp16.safetensors"], {}],
                }
            }
        },
        "UNETLoader": {
            "input": {"required": {"unet_name": [["flux1-dev.safetensors"], {}]}}
        },
        "UpscaleModelLoader": {
            "input": {
                "required": {
                    "model_name": ["COMBO", {"options": ["4x_ultrasharp.pth"]}]
                }
            }
        },
        "LoadImage": {
            "input": {"required": {"image": [["example.png"], {}]}}
        },
    }


def _mock_object_info_response(object_info):
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = object_info
    return mock_response


class TestValidateInput(unittest.TestCase):
    def test_valid_input_with_workflow_only(self):
        input_data = {"workflow": {"key": "value"}}
        validated_data, error = handler.validate_input(input_data)
        self.assertIsNone(error)
        self.assertEqual(
            validated_data,
            {"workflow": {"key": "value"}, "images": None, "output_path": None, "comfy_org_api_key": None},
        )

    def test_valid_input_with_workflow_and_images(self):
        input_data = {
            "workflow": {"key": "value"},
            "images": [{"name": "image1.png", "image": "base64string"}],
        }
        validated_data, error = handler.validate_input(input_data)
        self.assertIsNone(error)
        self.assertEqual(validated_data["workflow"], input_data["workflow"])
        self.assertEqual(validated_data["images"], input_data["images"])

    def test_input_missing_workflow(self):
        input_data = {"images": [{"name": "image1.png", "image": "base64string"}]}
        validated_data, error = handler.validate_input(input_data)
        self.assertIsNotNone(error)
        self.assertEqual(error, "Missing 'workflow' parameter")

    def test_input_with_invalid_images_structure(self):
        input_data = {
            "workflow": {"key": "value"},
            "images": [{"name": "image1.png"}],  # Missing 'image' key
        }
        validated_data, error = handler.validate_input(input_data)
        self.assertIsNotNone(error)
        self.assertEqual(
            error, "'images' must be a list of objects with 'name' and 'image' keys"
        )

    def test_invalid_json_string_input(self):
        input_data = "invalid json"
        validated_data, error = handler.validate_input(input_data)
        self.assertIsNotNone(error)
        self.assertEqual(error, "Invalid JSON format in input")

    def test_valid_json_string_input(self):
        input_data = '{"workflow": {"key": "value"}}'
        validated_data, error = handler.validate_input(input_data)
        self.assertIsNone(error)
        self.assertEqual(validated_data["workflow"], {"key": "value"})

    def test_empty_input(self):
        input_data = None
        validated_data, error = handler.validate_input(input_data)
        self.assertIsNotNone(error)
        self.assertEqual(error, "Please provide input")


class TestServerAndQueue(unittest.TestCase):
    @patch("handler.requests.get")
    def test_check_server_server_up(self, mock_requests):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_requests.return_value = mock_response

        result = handler.check_server("http://127.0.0.1:8188", 1, 50)
        self.assertTrue(result)

    @patch("handler._is_comfyui_process_alive", return_value=None)
    @patch("handler.requests.get")
    def test_check_server_server_down(self, mock_requests, mock_alive):
        mock_requests.side_effect = handler.requests.RequestException()
        result = handler.check_server("http://127.0.0.1:8188", 1, 50)
        self.assertFalse(result)

    @patch("handler.requests.post")
    def test_queue_workflow(self, mock_post):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"prompt_id": "123"}
        mock_post.return_value = mock_response

        result = handler.queue_workflow({"1": {"class_type": "X"}}, "client-1")
        self.assertEqual(result, {"prompt_id": "123"})

    @patch("handler.requests.get")
    def test_get_history(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"key": "value"}
        mock_get.return_value = mock_response

        result = handler.get_history("123")
        self.assertEqual(result, {"key": "value"})
        mock_get.assert_called_with("http://127.0.0.1:8188/api/history/123", timeout=30)


class TestUploadImages(unittest.TestCase):
    @patch("handler.requests.post")
    def test_upload_images_successful(self, mock_post):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        test_image_data = base64.b64encode(b"Test Image Data").decode("utf-8")
        images = [{"name": "test_image.png", "image": test_image_data}]

        responses = handler.upload_images(images, handler._read_images(images))
        self.assertEqual(responses["status"], "success")

    @patch("handler.requests.post")
    def test_upload_images_failed(self, mock_post):
        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.raise_for_status.side_effect = handler.requests.RequestException(
            "400 Client Error"
        )
        mock_post.return_value = mock_response

        test_image_data = base64.b64encode(b"Test Image Data").decode("utf-8")
        images = [{"name": "test_image.png", "image": test_image_data}]

        responses = handler.upload_images(images, handler._read_images(images))
        self.assertEqual(responses["status"], "error")


def _response(status, *chunks):
    """What requests.get(stream=True) returns."""
    response = MagicMock(status_code=status)
    response.__enter__.return_value = response
    response.raw.read1.side_effect = [*chunks, b""]
    return response


class TestImageUrls(unittest.TestCase):
    URL = "https://files.example/references/abc-00?until=1&token=SECRET"

    def _upload(self, answers, images=None):
        """Returns the result, everything printed, and the mocks of GET and POST."""
        log = io.StringIO()
        images = images or [{"name": "abc-00.jpg", "image": self.URL}]
        with patch("handler.requests.get", side_effect=answers) as get, patch(
            "handler.requests.post"
        ) as post, patch("handler.time.sleep"), redirect_stdout(log):
            result = handler.upload_images(images, handler._read_images(images))
        return result, log.getvalue(), get, post

    def test_url_is_downloaded_and_uploaded(self):
        result, log, get, post = self._upload([_response(200, b"jp", b"eg")])
        self.assertEqual(result["status"], "success")
        get.assert_called_once_with(
            self.URL, timeout=(5, 10), allow_redirects=False, stream=True
        )
        name, data, _ = post.call_args.kwargs["files"]["image"]
        self.assertEqual((name, data.read()), ("abc-00.jpg", b"jpeg"))
        self.assertNotIn("SECRET", log)

    def test_failed_download_is_an_error_without_the_url(self):
        gone = requests.ConnectionError(f"Max retries exceeded with url: {self.URL}")
        for answers, calls, reason in (
            ([_response(403)], 1, "status 403"),
            ([_response(404)], 1, "status 404"),
            ([_response(302)], 1, "status 302"),
            ([_response(200)], 1, "empty file"),
            ([_response(429)] * 3, 3, "status 429"),
            ([_response(503)] * 3, 3, "status 503"),
            ([gone] * 3, 3, "ConnectionError"),
            ([requests.ReadTimeout(self.URL)] * 3, 3, "ReadTimeout"),
            ([ValueError(self.URL)] * 3, 3, "ValueError"),
        ):
            result, log, get, post = self._upload(answers)
            self.assertEqual(
                (result["status"], result["details"]),
                ("error", [f"Error downloading abc-00.jpg: {reason}"]),
            )
            self.assertEqual(get.call_count, calls)
            post.assert_not_called()
            self.assertNotIn("SECRET", log)
            self.assertNotIn("files.example", log)

    def test_all_images_are_downloaded_at_the_same_time(self):
        together = threading.Barrier(5, timeout=5)

        def get(url, **kwargs):
            together.wait()
            return _response(200, b"jp", b"eg")

        result, *_ = self._upload(get, [{"name": str(i), "image": self.URL} for i in range(5)])
        self.assertEqual(result["status"], "success")

    def test_endless_or_huge_downloads_are_given_up(self):
        for limit, reason in (("TOTAL_S", "not finished after 0 s"), ("MAX_MB", "larger than 0 MB")):
            endless = _response(200)
            endless.raw.read1.side_effect = None
            endless.raw.read1.return_value = b"x"
            with patch(f"handler.DOWNLOAD_{limit}", 0):
                result, log, get, post = self._upload([endless])
            self.assertEqual(result["details"], [f"Error downloading abc-00.jpg: {reason}"])
            self.assertEqual(get.call_count, 1)
            post.assert_not_called()

    def test_other_urls_are_not_taken_for_base64(self):
        for url in ("http://files.example/a?token=SECRET", "HTTPS://files.example/a", " https://a"):
            result, log, get, post = self._upload([], [{"name": "a.jpg", "image": url}])
            self.assertEqual(
                result["details"], ["Error downloading a.jpg: only https:// URLs are supported"]
            )
            post.assert_not_called()

    def test_download_starts_while_another_job_uses_comfyui(self):
        requested = threading.Event()

        def get(url, **kwargs):
            requested.set()
            return _response(200, b"jp", b"eg")

        body = {"workflow": {}, "images": [{"name": "a.jpg", "image": self.URL}]}
        with patch("handler.requests.get", get), patch(
            "handler._run_workflow", return_value={"files": [], "errors": []}
        ) as run:
            job = threading.Thread(target=handler.handler, args=({"id": "j", "input": body},))
            with handler.COMFY_LOCK:
                job.start()
                self.assertTrue(requested.wait(5))
                run.assert_not_called()
            job.join(5)
            run.assert_called_once()

    def test_second_attempt_can_succeed(self):
        for first in (requests.ConnectionError(self.URL), _response(500)):
            result, log, get, post = self._upload(
                [first, _response(200, b"jp", b"eg")]
            )
            self.assertEqual(result["status"], "success")

    def test_urls_and_base64_keep_their_names(self):
        encoded = base64.b64encode(b"png").decode()
        result, log, get, post = self._upload(
            [_response(200, b"jp", b"eg")],
            [
                {"name": "a.png", "image": encoded},
                {"name": "b.jpg", "image": self.URL},
                {"name": "c.png", "image": f"data:image/png;base64,{encoded}"},
            ],
        )
        uploads = [call.kwargs["files"]["image"] for call in post.call_args_list]
        self.assertEqual(
            [(name, data.read()) for name, data, _ in uploads],
            [("a.png", b"png"), ("b.jpg", b"jpeg"), ("c.png", b"png")],
        )

    @patch("handler._comfy_server_status", return_value={"reachable": True})
    @patch("handler.queue_workflow")
    @patch("handler.check_server", return_value=True)
    def test_job_fails_before_it_reaches_comfyui(self, mock_check, mock_queue, mock_status):
        images = [{"name": "abc-00.jpg", "image": self.URL}]
        with patch("handler.requests.get", return_value=_response(403)):
            result = handler.handler({"id": "j", "input": {"workflow": {}, "images": images}})
        self.assertEqual(result["details"], ["Error downloading abc-00.jpg: status 403"])
        self.assertNotIn("SECRET", str(result))
        mock_queue.assert_not_called()


class TestGetAvailableModels(unittest.TestCase):
    @patch("handler.requests.get")
    def test_returns_all_model_types(self, mock_get):
        mock_get.return_value = _mock_object_info_response(_make_object_info())
        available = handler.get_available_models()
        self.assertEqual(
            available["checkpoints"],
            ["sd_xl_base_1.0.safetensors", "subdir/anime_v2.safetensors"],
        )
        self.assertEqual(available["loras"], ["detail_tweaker.safetensors"])
        self.assertEqual(available["vae"], ["sdxl_vae.safetensors"])
        self.assertEqual(
            available["text_encoders"],
            ["clip_l.safetensors", "t5xxl_fp16.safetensors"],
        )
        self.assertEqual(available["diffusion_models"], ["flux1-dev.safetensors"])
        self.assertEqual(available["upscale_models"], ["4x_ultrasharp.pth"])

    @patch("handler.requests.get")
    def test_returns_empty_dict_when_unreachable(self, mock_get):
        mock_get.side_effect = handler.requests.RequestException("boom")
        self.assertEqual(handler.get_available_models(), {})


class TestValidateWorkflowModels(unittest.TestCase):
    def _validate(self, workflow, object_info=None):
        with patch("handler.requests.get") as mock_get:
            mock_get.return_value = _mock_object_info_response(
                object_info if object_info is not None else _make_object_info()
            )
            return handler.validate_workflow_models(workflow)

    def test_all_references_present(self):
        workflow = {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "sd_xl_base_1.0.safetensors"},
            },
            "2": {
                "class_type": "LoraLoader",
                "inputs": {"lora_name": "detail_tweaker.safetensors", "model": ["1", 0]},
            },
            "3": {"class_type": "KSampler", "inputs": {"seed": 42}},
        }
        self.assertIsNone(self._validate(workflow))

    def test_subfolder_relative_name_present(self):
        workflow = {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "subdir/anime_v2.safetensors"},
            }
        }
        self.assertIsNone(self._validate(workflow))

    def test_missing_checkpoint(self):
        workflow = {
            "4": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "does_not_exist.safetensors"},
            }
        }
        error = self._validate(workflow)
        self.assertIsNotNone(error)
        self.assertIn("does_not_exist.safetensors", error)
        self.assertIn("checkpoints", error)
        self.assertIn("/runpod-volume/models/checkpoints/", error)
        self.assertIn("sd_xl_base_1.0.safetensors", error)  # lists available

    def test_multiple_missing_models_reported_together(self):
        workflow = {
            "1": {
                "class_type": "LoraLoader",
                "inputs": {"lora_name": "missing_lora.safetensors"},
            },
            "2": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "missing_vae.safetensors"},
            },
            "3": {
                "class_type": "DualCLIPLoader",
                "inputs": {
                    "clip_name1": "missing_clip.safetensors",
                    "clip_name2": "t5xxl_fp16.safetensors",
                },
            },
        }
        error = self._validate(workflow)
        self.assertIsNotNone(error)
        self.assertIn("missing_lora.safetensors", error)
        self.assertIn("/runpod-volume/models/loras/", error)
        self.assertIn("missing_vae.safetensors", error)
        self.assertIn("/runpod-volume/models/vae/", error)
        self.assertIn("missing_clip.safetensors", error)
        self.assertIn("/runpod-volume/models/text_encoders/", error)
        # the valid second clip must not be reported
        self.assertNotIn("'t5xxl_fp16.safetensors' not found", error)

    def test_missing_model_in_v3_schema_node(self):
        workflow = {
            "1": {
                "class_type": "UpscaleModelLoader",
                "inputs": {"model_name": "missing.pth"},
            }
        }
        error = self._validate(workflow)
        self.assertIsNotNone(error)
        self.assertIn("/runpod-volume/models/upscale_models/missing.pth", error)

    def test_list_placeholder_gets_specific_message(self):
        workflow = {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "__list__"},
            }
        }
        error = self._validate(workflow)
        self.assertIsNotNone(error)
        self.assertIn("placeholder", error)
        self.assertIn("__list__", error)
        self.assertIn("UI default", error)

    def test_case_mismatch_gets_hint(self):
        workflow = {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "SD_XL_Base_1.0.safetensors"},
            }
        }
        error = self._validate(workflow)
        self.assertIsNotNone(error)
        self.assertIn("case-sensitive", error)
        self.assertIn("sd_xl_base_1.0.safetensors", error)

    def test_linked_inputs_are_skipped(self):
        workflow = {
            "1": {
                "class_type": "LoraLoader",
                "inputs": {"lora_name": ["7", 0], "model": ["1", 0]},
            }
        }
        self.assertIsNone(self._validate(workflow))

    def test_unregistered_loader_is_skipped(self):
        # UnetLoaderGGUF is a known loader type but not present in this
        # ComfyUI build's /object_info — leave it to ComfyUI's validation.
        workflow = {
            "1": {
                "class_type": "UnetLoaderGGUF",
                "inputs": {"unet_name": "whatever.gguf"},
            }
        }
        self.assertIsNone(self._validate(workflow))

    def test_missing_input_image(self):
        workflow = {
            "1": {
                "class_type": "LoadImage",
                "inputs": {"image": "/runpod-volume/not_uploaded.png"},
            }
        }
        error = self._validate(workflow)
        self.assertIsNotNone(error)
        self.assertIn("/runpod-volume/not_uploaded.png", error)
        self.assertIn("images", error)

    def test_annotated_image_reference_is_skipped(self):
        workflow = {
            "1": {
                "class_type": "LoadImage",
                "inputs": {"image": "result.png [output]"},
            }
        }
        self.assertIsNone(self._validate(workflow))

    def test_fails_open_when_object_info_unreachable(self):
        workflow = {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "does_not_exist.safetensors"},
            }
        }
        with patch("handler.requests.get") as mock_get:
            mock_get.side_effect = handler.requests.RequestException("network blip")
            self.assertIsNone(handler.validate_workflow_models(workflow))


    @patch("handler.requests.get")
    def test_requests_only_the_loader_classes_of_the_workflow(self, mock_get):
        mock_get.return_value = _mock_object_info_response({})
        handler.validate_workflow_models(
            {
                "1": {"class_type": "VAELoader", "inputs": {"vae_name": "a"}},
                "2": {"class_type": "VAELoader", "inputs": {"vae_name": "b"}},
                "3": {"class_type": "KSampler", "inputs": {}},
                "4": {"class_type": ["malformed"], "inputs": {}},
            }
        )
        mock_get.assert_called_once_with(
            "http://127.0.0.1:8188/api/object_info/VAELoader", timeout=10
        )


class TestReadAhead(unittest.TestCase):
    WORKFLOW = {
        "1": {"class_type": "VAELoader", "inputs": {"vae_name": "vae.safetensors"}},
        "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "sub/unet.safetensors"}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "te.safetensors"}},
        "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": "te.safetensors"}},
        "5": {"class_type": "LoraLoader", "inputs": {"lora_name": "missing.safetensors"}},
        "6": {"class_type": "CLIPLoader", "inputs": {"clip_name": ["7", 0]}},
        "7": "malformed",
    }

    def setUp(self):
        self.root = tempfile.TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        for name in ("vae/vae", "diffusion_models/sub/unet", "text_encoders/te"):
            path = os.path.join(self.root.name, f"{name}.safetensors")
            os.makedirs(os.path.dirname(path))
            with open(path, "wb") as f:
                f.write(b"x" * 1_000_000)
        roots = patch("handler.MODEL_ROOTS", ("/missing", self.root.name))
        roots.start()
        self.addCleanup(roots.stop)

    def _read_ahead(self, stop):
        out = io.StringIO()
        with redirect_stdout(out):
            handler.read_ahead_models(self.WORKFLOW, stop)
        return out.getvalue()

    def test_finds_files_in_the_order_they_are_needed(self):
        files = handler._workflow_model_files(self.WORKFLOW)
        self.assertEqual(
            [os.path.relpath(path, self.root.name) for path in files],
            [
                "text_encoders/te.safetensors",
                "diffusion_models/sub/unet.safetensors",
                "vae/vae.safetensors",
            ],
        )

    def test_reads_all_files_even_if_one_is_broken(self):
        os.symlink("/missing", os.path.join(self.root.name, "text_encoders", "x"))
        with patch("handler._workflow_model_files") as files:
            files.return_value = [
                os.path.join(self.root.name, name)
                for name in ("text_encoders/x", "text_encoders/te.safetensors")
            ]
            report = self._read_ahead(threading.Event())
        self.assertIn("text_encoders/x ahead failed", report)
        self.assertIn("Read 0.001 GB", report)
        self.assertIn("Read 0.003 GB", self._read_ahead(threading.Event()))

    def test_reads_nothing_once_stopped(self):
        stop = threading.Event()
        stop.set()
        self.assertEqual(self._read_ahead(stop), "")


class TestDeliverOutput(unittest.TestCase):
    def test_base64(self):
        entry, error = handler._deliver_output("a/b/out.webp", "out.webp", b"data")
        self.assertIsNone(error)
        self.assertEqual(
            entry, {"filename": "out.webp", "type": "base64", "data": "ZGF0YQ=="}
        )

    @patch.dict(os.environ, {"BUCKET_ENDPOINT_URL": "https://b.s3.eu-west-1.amazonaws.com"})
    def test_s3(self):
        client = MagicMock()
        client.generate_presigned_url.return_value = "https://signed"
        log = io.StringIO()
        with patch("handler.S3_CLIENT", client), redirect_stdout(log):
            entry, error = handler._deliver_output("a/b/out.webp", "out.webp", b"data")
        self.assertIsNone(error)
        self.assertIn("Uploaded out.webp", log.getvalue())
        self.assertNotIn("https://signed", log.getvalue())
        self.assertEqual(
            entry, {"filename": "out.webp", "type": "s3_url", "data": "https://signed"}
        )
        upload = client.put_object.call_args.kwargs
        self.assertEqual((upload["Bucket"], upload["Key"]), ("a", "b/out.webp"))
        self.assertEqual((upload["Body"], upload["ContentType"]), (b"data", "image/webp"))

    @patch.dict(os.environ, {"BUCKET_ENDPOINT_URL": "https://b.s3.eu-west-1.amazonaws.com"})
    def test_s3_without_keys_is_an_error(self):
        with patch("handler.S3_CLIENT", None):
            entry, error = handler._deliver_output("a/b/out.webp", "out.webp", b"data")
        self.assertIsNone(entry)
        self.assertIn("BUCKET_ACCESS_KEY_ID", error)


    @patch.dict(
        os.environ,
        {
            "BUCKET_ENDPOINT_URL": "https://bucket.account.r2.cloudflarestorage.com",
            "BUCKET_ACCESS_KEY_ID": "x",
            "BUCKET_SECRET_ACCESS_KEY": "x",
        },
    )
    def test_s3_upload_is_one_request_without_a_go_ahead(self):
        sent = []

        def answer(request, **kwargs):
            sent.append(request)
            return AWSResponse(request.url, 200, {}, MagicMock(stream=lambda: iter(())))

        client = handler._create_s3_client()
        config = client.meta.config
        self.assertEqual((config.connect_timeout, config.read_timeout), (5, 20))
        client.meta.events.register("before-send.s3", answer)
        with patch("handler.S3_CLIENT", client):
            link = handler._upload_to_s3("user/run/out.png", b"data")
        self.assertEqual(len(sent), 1)
        self.assertNotIn("Expect", sent[0].headers)
        file = "https://bucket.account.r2.cloudflarestorage.com/user/run/out.png"
        self.assertEqual(sent[0].url, file)
        self.assertEqual(link.split("?")[0], file)


class TestOutputPath(unittest.TestCase):
    @patch.dict(os.environ, {"BUCKET_ENDPOINT_URL": "https://account.r2.cloudflarestorage.com/outputs"})
    def test_folder_of_the_uploads(self):
        default = f"{time.strftime('%m-%y')}/job"
        for fields, folder in (
            ({"outputPath": "user/flow/run"}, "user/flow/run"),
            ({"outputPath": "user/"}, "user"),
            ({"outputPath": None}, default),
            ({}, default),
        ):
            client = MagicMock()
            files = [("x_1.jpg", b"data"), ("x_2.jpg", b"data")]
            with patch("handler.S3_CLIENT", client), patch(
                "handler._run_workflow", return_value={"files": files, "errors": []}
            ):
                handler.handler({"id": "job", "input": {"workflow": {}, **fields}})
            paths = {
                f"{call.kwargs['Bucket']}/{call.kwargs['Key']}"
                for call in client.put_object.call_args_list
            }
            self.assertEqual(paths, {f"{folder}/x_1.jpg", f"{folder}/x_2.jpg"})

    def test_no_file_overwrites_another_one_of_the_same_job(self):
        first, other, second = handler._output_paths("run", ["a_1_.jpg", "b_1_.jpg", "a_1_.jpg"])
        self.assertEqual((first, other), ("run/a_1_.jpg", "run/b_1_.jpg"))
        self.assertRegex(second, r"^run/a_1_[0-9a-f]{8}\.jpg$")

    def test_invalid_folders_are_rejected(self):
        for output_path in (
            "", "/", "/a/b", "a//b", "a/../b", "../a", "a/.b", "a b/c", "a@b.c/d",
            "kullanıcı/run", "a/b\n", "a" * 256, 5, ["a/b"],
        ):
            data, error = handler.validate_input({"workflow": {}, "outputPath": output_path})
            self.assertIsNone(data, output_path)
            self.assertIn("outputPath", error)


class TestConcurrentHandler(unittest.TestCase):
    def test_next_job_runs_while_the_last_result_is_delivered(self):
        running, started, both_started = [], [], threading.Event()

        def run_workflow(data, stopped):
            running.append(data)
            self.assertEqual(len(running), 1)
            started.append(data)
            if len(started) == 2:
                both_started.set()
            time.sleep(0.01)
            running.pop()
            return {"files": [(data["workflow"], b"data")], "errors": []}

        def deliver(path, filename, data):
            self.assertTrue(both_started.wait(5))
            return {"filename": filename}, None

        async def run_jobs():
            return await asyncio.gather(
                *(
                    handler.concurrent_handler({"id": name, "input": {"workflow": name}})
                    for name in ("a", "b")
                )
            )

        with patch("handler._run_workflow", run_workflow), patch(
            "handler._deliver_output", deliver
        ):
            results = asyncio.run(run_jobs())
        self.assertEqual(
            [result["images"] for result in results], [[{"filename": "a"}], [{"filename": "b"}]]
        )

    def test_stopped_jobs_give_way_to_the_next_one(self):
        started, first_started = [], threading.Event()

        def run_workflow(data, stopped):
            started.append(data["workflow"])
            if data["workflow"] == "running":
                first_started.set()
                self.assertTrue(stopped.wait(5))
            return {"files": [(data["workflow"], b"data")], "errors": []}

        def job(name):
            return handler.concurrent_handler({"id": name, "input": {"workflow": name}})

        async def run_jobs():
            running = asyncio.create_task(job("running"))
            await asyncio.to_thread(first_started.wait, 5)
            waiting = asyncio.create_task(job("waiting"))
            await asyncio.sleep(0.05)
            waiting.cancel()
            running.cancel()
            await asyncio.gather(running, waiting, return_exceptions=True)
            await job("next")

        with patch("handler._run_workflow", run_workflow), patch(
            "handler._deliver_output", return_value=({}, None)
        ) as deliver:
            asyncio.run(run_jobs())
        self.assertEqual(started, ["running", "next"])
        deliver.assert_called_once()
        self.assertEqual(deliver.call_args.args[1:], ("next", b"data"))


class TestHandlerPreflightOrdering(unittest.TestCase):
    """The pre-flight must run before queue_workflow and not block valid jobs."""

    @patch("handler.queue_workflow")
    @patch("handler.check_server", return_value=True)
    @patch("handler.requests.get")
    def test_preflight_failure_short_circuits_queue(
        self, mock_get, mock_check_server, mock_queue
    ):
        mock_get.return_value = _mock_object_info_response(_make_object_info())
        job = {
            "id": "job-1",
            "input": {
                "workflow": {
                    "1": {
                        "class_type": "CheckpointLoaderSimple",
                        "inputs": {"ckpt_name": "missing.safetensors"},
                    }
                }
            },
        }
        result = handler.handler(job)
        self.assertIn("error", result)
        self.assertIn("missing.safetensors", result["error"])
        mock_queue.assert_not_called()

    @patch("handler._comfy_server_status")
    @patch("handler._run_workflow")
    def test_worker_is_replaced_only_if_comfyui_is_gone(self, mock_run, mock_status):
        job = {"id": "job-3", "input": {"workflow": {}}}
        for output, reachable, replaced in (
            ({"error": "crashed"}, False, True),
            ({"error": "bad node"}, True, False),
            ({"files": [], "errors": ["Failed to fetch"]}, False, True),
            ({"files": [], "errors": []}, False, False),
        ):
            mock_run.return_value = output
            mock_status.return_value = {"reachable": reachable}
            self.assertEqual("refresh_worker" in handler.handler(job), replaced)

        # ComfyUI may still be starting when a job is rejected for its input
        mock_status.return_value = {"reachable": False}
        self.assertNotIn("refresh_worker", handler.handler({"id": "x", "input": None}))

    @patch("handler.requests.post")
    @patch("handler.get_history", return_value={"abc": {"outputs": {}}})
    @patch("handler.queue_workflow", return_value={"prompt_id": "abc"})
    @patch("handler.websocket.WebSocket")
    @patch("handler.validate_workflow_models", return_value=None)
    @patch("handler.check_server", return_value=True)
    def test_stopped_job_is_interrupted_in_comfyui(
        self, mock_check, mock_preflight, mock_ws_cls, mock_queue, mock_history, mock_post
    ):
        stopped = threading.Event()

        def receive():
            if not stopped.is_set():
                stopped.set()
                raise websocket.WebSocketTimeoutException
            mock_post.assert_called_once()
            return json.dumps(
                {"type": "executing", "data": {"node": None, "prompt_id": "abc"}}
            )

        mock_ws_cls.return_value.recv = receive
        handler._run_workflow({"workflow": {}}, stopped)
        mock_post.assert_called_once_with(
            f"http://{handler.COMFY_HOST}/api/interrupt",
            json={"prompt_id": "abc"},
            timeout=30,
        )

    @patch("handler.get_history")
    @patch("handler.queue_workflow")
    @patch("handler.websocket.WebSocket")
    @patch("handler.check_server", return_value=True)
    @patch("handler.requests.get")
    def test_valid_workflow_reaches_queue_unchanged(
        self, mock_get, mock_check_server, mock_ws_cls, mock_queue, mock_history
    ):
        mock_get.return_value = _mock_object_info_response(_make_object_info())
        mock_queue.return_value = {"prompt_id": "abc"}
        mock_history.return_value = {"abc": {"outputs": {"9": {"images": []}}}}

        mock_ws = MagicMock()
        mock_ws.recv.return_value = json.dumps(
            {"type": "executing", "data": {"node": None, "prompt_id": "abc"}}
        )
        mock_ws_cls.return_value = mock_ws

        workflow = {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "sd_xl_base_1.0.safetensors"},
            }
        }
        job = {"id": "job-2", "input": {"workflow": workflow}}
        result = handler.handler(job)

        self.assertNotIn("error", result)
        mock_queue.assert_called_once()
        self.assertEqual(mock_queue.call_args[0][0], workflow)


if __name__ == "__main__":
    unittest.main()
