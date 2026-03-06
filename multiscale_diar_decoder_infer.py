# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Wrapper around NeMo MSDD diarization inference with lightweight config validation.

This module keeps the original Hydra entrypoint but structures runtime logic in classes,
making the script easier to read, test and extend.
"""

from dataclasses import dataclass
from typing import List

import torch
from nemo.collections.asr.models.configs.diarizer_config import MSDDParams
from nemo.collections.asr.models.msdd_models import NeuralDiarizer
from nemo.core.config import hydra_runner
from omegaconf import DictConfig, OmegaConf

torch.backends.cuda.preferred_linalg_library("magma")

"""
Run the entire speaker diarization pipeline: VAD, clustering diarizer for initializing clustering then Multi-scale Diarization Decoder (MSDD).
python multiscale_diar_decoder_infer.py --config-path='../conf/inference' --config-name='diar_infer_telephonic.yaml' \
    diarizer.vad.model_path=<NeMo VAD model path> \
    diarizer.msdd_model.model_path=<NeMo MSDD model path> \
    diarizer.oracle_vad=False \
    diarizer.manifest_filepath=<test_manifest> \
    diarizer.out_dir=<test_temp_dir> \
"""


@dataclass
class MSDDConfigCheck:
    """Validation result for the `diarizer.msdd_model.parameters` block."""

    loaded_keys: List[str]
    expected_keys: List[str]
    missing_keys: List[str]


class DiarizationRunner:
    """Runs config checks and launches `NeuralDiarizer` inference."""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg

    def validate_msdd_parameters(self) -> MSDDConfigCheck:
        """Checks that required MSDD keys exist in runtime config."""
        msdd_parameters = self.cfg.diarizer.msdd_model.parameters
        loaded_keys = sorted(list(msdd_parameters.keys()))
        expected_keys = sorted(list(MSDDParams.__dataclass_fields__.keys()))
        missing_keys = sorted([key for key in expected_keys if key not in msdd_parameters])
        return MSDDConfigCheck(loaded_keys=loaded_keys, expected_keys=expected_keys, missing_keys=missing_keys)

    def log_msdd_check(self, check: MSDDConfigCheck) -> None:
        """Prints compact diagnostics for faster config troubleshooting."""
        print("[DEBUG] Loaded msdd_model.parameters:")
        print(OmegaConf.to_yaml(self.cfg.diarizer.msdd_model.parameters, resolve=True))
        print(f"[DEBUG] Loaded msdd_model.parameters keys: {check.loaded_keys}")
        print(f"[DEBUG] Expected MSDDParams keys (NeMo schema): {check.expected_keys}")
        print(f"[DEBUG] Missing required MSDD parameters: {check.missing_keys}")

    def run(self) -> None:
        """Executes full diarization pipeline."""
        check = self.validate_msdd_parameters()
        self.log_msdd_check(check)

        diarizer_model = NeuralDiarizer(cfg=self.cfg).to(self.cfg.device)
        diarizer_model.diarize()


@hydra_runner(config_path="../conf/inference", config_name="diar_infer_telephonic.yaml")
def main(cfg: DictConfig):
    """Hydra entrypoint."""
    DiarizationRunner(cfg).run()


if __name__ == '__main__':
    main()
