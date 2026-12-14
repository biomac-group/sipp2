# assets/

Put the files you downloaded here, then run `python3 scripts/setup.py`. Details: `docs/SETUP.md`.
Nothing in this folder except this README is committed to git.

| Download | From | Needed for |
|---|---|---|
| `SMPL_python_v.1.1.0.zip` | <https://smpl.is.tue.mpg.de>, *SMPL for Python*, version 1.1.0 | everything |
| `skel_models_v1.1.zip` | <https://skel.is.tue.mpg.de> | SMPL/Picture + OpenSim |
| HIT pretrained models (zip, or a folder with `hit_male/` and `hit_female/`) | <https://hit.is.tue.mpg.de>, *Download* | HIT tissue model |
| `sam-3d-body-dinov3/` | <https://huggingface.co/facebook/sam-3d-body-dinov3> | Picture modes |
| SKIM dataset (zip or tar, the unpacked folder, or only its `S1/` folder) | <https://gvv-assets.mpi-inf.mpg.de/soma>, *Register* | SOMA tissue model |

File and folder names do not matter: the setup script recognises each download by its content.
Zip files can stay zipped. SAM 3D Body stays a folder; from a SKIM zip or tar only subject S1 is unpacked, into `soma_s1/`.
