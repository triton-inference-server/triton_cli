# Copyright 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import pytest

from triton_cli.common import TritonCLIException
from triton_cli.repository import ModelRepository


def test_add_local_source_with_prefix(tmp_path):
    model_file = tmp_path / "model.onnx"
    payload = b"dummy-model-bytes"
    model_file.write_bytes(payload)

    repo_dir = tmp_path / "repo"
    repo = ModelRepository(path=repo_dir)
    repo.add("my_model", source=f"local:{model_file}", verbose=False)

    copied = repo_dir / "my_model" / "1" / "model.onnx"
    assert copied.read_bytes() == payload


def test_add_local_source_without_prefix(tmp_path):
    model_file = tmp_path / "model.onnx"
    payload = b"bare-path-bytes"
    model_file.write_bytes(payload)

    repo_dir = tmp_path / "repo"
    repo = ModelRepository(path=repo_dir)
    repo.add("my_model", source=str(model_file), verbose=False)

    copied = repo_dir / "my_model" / "1" / "model.onnx"
    assert copied.read_bytes() == payload


def test_add_local_source_preserves_inner_prefix_substring(tmp_path):
    nested_dir = tmp_path / "local:models"
    nested_dir.mkdir()
    model_file = nested_dir / "model.onnx"
    payload = b"nested-prefix-bytes"
    model_file.write_bytes(payload)

    repo_dir = tmp_path / "repo"
    repo = ModelRepository(path=repo_dir)
    repo.add("my_model", source=f"local:{model_file}", verbose=False)

    copied = repo_dir / "my_model" / "1" / "model.onnx"
    assert copied.read_bytes() == payload


def test_add_local_source_relative_path_and_repeated_prefix(tmp_path, monkeypatch):
    model_file = tmp_path / "local:model.onnx"
    payload = b"relative-repeated-prefix-bytes"
    model_file.write_bytes(payload)
    monkeypatch.chdir(tmp_path)

    repo_dir = tmp_path / "repo"
    repo = ModelRepository(path=repo_dir)
    repo.add("my_model", source="local:local:model.onnx", verbose=False)

    copied = repo_dir / "my_model" / "1" / "local:model.onnx"
    assert copied.read_bytes() == payload


def test_add_local_source_empty_after_prefix_raises(tmp_path):
    repo_dir = tmp_path / "repo"
    repo = ModelRepository(path=repo_dir)

    with pytest.raises(TritonCLIException, match="Local file path must be non-empty"):
        repo.add("my_model", source="local:", verbose=False)

    assert not (repo_dir / "my_model").exists()


def test_add_local_source_missing_path_reports_stripped_path(tmp_path):
    missing = tmp_path / "does_not_exist.onnx"
    repo_dir = tmp_path / "repo"
    repo = ModelRepository(path=repo_dir)

    with pytest.raises(TritonCLIException) as exc_info:
        repo.add("my_model", source=f"local:{missing}", verbose=False)

    assert (
        str(exc_info.value)
        == f"Local file path '{missing}' provided by --source does not exist"
    )
    assert not (repo_dir / "my_model").exists()


@pytest.mark.parametrize("with_prefix", [True, False])
def test_add_local_source_directory_raises_without_creating_model_dir(
    tmp_path, with_prefix
):
    model_dir = tmp_path / "gpt-oss-120b"
    model_dir.mkdir()
    (model_dir / "model.onnx").write_bytes(b"inside-dir")

    source = f"local:{model_dir}" if with_prefix else str(model_dir)
    repo_dir = tmp_path / "repo"
    repo = ModelRepository(path=repo_dir)

    with pytest.raises(TritonCLIException) as exc_info:
        repo.add("my_model", source=source, verbose=False)

    assert (
        str(exc_info.value)
        == f"Local source path '{model_dir}' provided by --source must be a file"
    )
    assert not (repo_dir / "my_model").exists()
