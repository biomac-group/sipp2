# Third-party notices

The [MIT License](LICENSE) of this repository covers only the code written for SIPP Web. It does not cover the third-party components below. Each one stays under its own licence.

## Included in this repository

| Component | Location | Licence |
|---|---|---|
| HIT (Keller et al., 2024) code and sample SMPL parameters | `reference/HIT/` (pretrained models excluded) | BSD-style licence with a non-commercial clause, see `reference/HIT/LICENSE.txt`. Copyright (c) 2024 Marilyn Keller. Modified for CPU/GPU device selection and the SMPL model path. |
| LEAP (Mihajlovic et al., 2021) | `reference/HIT/hit/external/leap/` | BSD-style licence with a non-commercial clause, see `reference/HIT/hit/external/leap/LICENSE.txt`. Copyright (c) 2021 Marko Mihajlovic, Yan Zhang, Michael J. Black, Siyu Tang. |
| SIPP research code (Gambietz et al.) | `reference/src/`, `reference/scripts/`, `reference/tests/`, `reference/data/` | From <https://github.com/gambimar/sipp>. TODO (maintainers): that repository has no licence file. State the licence here before publishing. |
| Rajagopal et al. (2016) full-body OpenSim model, adapted | `reference/data/resources/unscaled_generic*.osim` | Credits and publication are kept inside the model files. Check the licence of the original model on SimTK before redistribution. |
| SMPL mesh topology (triangle list) and SMPL vertex indices | `reference/data/resources/smpl_faces.npy`, `landmarks.csv`, `avatar_head_faces.txt` | Derived from the SMPL model (Max Planck Society). Also published in gambimar/sipp. |
| Picture-mode sample illustration | `frontend/public/sample_pose.png` | TODO (maintainers): confirm the source and licence of the image. |

## Not included: obtained by each user

These are fetched or installed with `scripts/setup.py` after the user has accepted the licence. See [docs/EXTERNAL_ASSETS.md](docs/EXTERNAL_ASSETS.md).

| Component | Source | Licence (summary, see source) |
|---|---|---|
| SMPL body model v1.1.0 | <https://smpl.is.tue.mpg.de> | SMPL Model License (Max Planck Society), non-commercial scientific research. No redistribution. |
| SKEL model and code | <https://skel.is.tue.mpg.de>, <https://github.com/MarilynKeller/SKEL> | Max Planck non-commercial research licence. No distribution of data or software. Local changes are kept as `patches/skel-sipp-webapp.patch`. |
| HIT pretrained models | <https://hit.is.tue.mpg.de> | See the HIT project page. |
| SMPL-Fitting (Bojanić et al.), including the SMPLify GMM prior and FAUST demo data it ships | <https://github.com/gambimar/SMPL-Fitting> (fork of <https://github.com/DavidBoja/SMPL-Fitting>) | No licence file in the repository. The SMPLify prior and FAUST data are under their Max Planck licences. |
| pyTorchChamferDistance | <https://github.com/DavidBoja/pyTorchChamferDistance> (submodule of SMPL-Fitting) | See `LICENSE.md` in that repository. |
| SKIM dataset (SOMA anatomy, subject S1), Alvarado et al., ECCV 2026 | <https://gvv-assets.mpi-inf.mpg.de/soma>, code <https://github.com/edualvarado/SOMA> | Dataset: the terms accepted at download. TODO (maintainers): summarise them here. The SOMA code is MIT; SIPP Web does not use it. |
| SAM 3D Body code and checkpoint (Meta) | <https://github.com/facebookresearch/sam-3d-body>, <https://huggingface.co/facebook/sam-3d-body-dinov3> | SAM License. The code is cloned while the `picture` image is built; the checkpoint is gated and downloaded by each user. |
| MHR code and model assets (Meta) | <https://github.com/facebookresearch/MHR> | Apache-2.0. Cloned and downloaded while the `picture` image is built. |
| MoGe and the MoGe-2 model (Microsoft) | <https://github.com/microsoft/MoGe>, <https://huggingface.co/Ruicheng/moge-2-vitl-normal> | MIT (DINOv2 parts Apache-2.0); see the model card for the weights. The weights are downloaded by the `picture` service on first start. |
| Detectron2 and the ViTDet COCO detector (Meta) | <https://github.com/facebookresearch/detectron2> | Apache-2.0. Installed while the `picture` image is built; the weights are downloaded on first start. |

Software installed while building the Docker images (for example OpenSim, Blender, PyTorch and the Python packages in `worker/requirements.txt`) is downloaded from its original source at build time. It is not redistributed by this repository.
