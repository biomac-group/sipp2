# SIPP 2.0

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25290620.svg)](https://doi.org/10.5281/zenodo.25290620)

![From one photo to a 3D body, its tissues and a personalised OpenSim model, with screenshots of the web app](docs/images/overview.png)

## Setup

You need Linux (or Windows via WSL2, untested) with Docker (Compose v2.30+), `git`, Python 3 and about 40 GB of free disk space, and an NVIDIA GPU with at least 8 GB of VRAM and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

**1. Clone**

```bash
git clone https://github.com/biomac-group/sipp2.git
cd sipp2
```

**2. Download the models into `assets/`.** Each needs a free registration; keep the zips as they are.

- SMPL: [smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de) → *SMPL for Python* v1.1.0 (`SMPL_python_v.1.1.0.zip`)
- SKEL: [skel.is.tue.mpg.de](https://skel.is.tue.mpg.de) (`skel_models_v1.1.zip`)
- HIT: [hit.is.tue.mpg.de](https://hit.is.tue.mpg.de) → pretrained models
- SAM 3D Body: [huggingface.co/facebook/sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3) (request access) into `assets/sam-3d-body-dinov3/`. If you struggle with the Hugging Face download, just copy all the files from the `sam-3d-body-dinov3` folder into `assets`.

**3. Set up**

```bash
python3 scripts/setup.py
```

**4. Start**

```bash
docker compose up -d --build
```

Then open <http://localhost:8080>. The first build takes 20–40 minutes.

To use another port, for example because port 8080 is taken, set `SIPP_PORT` in `.env` and restart with `docker compose up -d`:

```bash
SIPP_PORT=8081         # the page is then at http://localhost:8081
SIPP_REDIS_PORT=6380   # only if 6379 is taken too, e.g. by a second copy of SIPP 2.0
```

For details, optional parts and everyday use, see [docs/SETUP.md](docs/SETUP.md). If something goes wrong, see [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

## More

- [Results](docs/RESULTS.md): SIPP 2.0 vs SIPP, and where to take the picture from
- [Best photo angle](docs/RESULTS.md#best-photo-angle): recommendations for optimal image capture
- [Scientific pipeline](docs/SCIENTIFIC_PIPELINE.md): what the modes do
- [External assets](docs/EXTERNAL_ASSETS.md): downloads, licences, pinned versions
- [Architecture](docs/ARCHITECTURE.md) and [Development](docs/DEVELOPMENT.md)

## Citation

If you use SIPP 2.0, please cite this repository and the original SIPP paper.

This repository:

```bibtex
@software{gambietz2026sipp2,
    author = {Gambietz, Markus and Shams, Muntaha and Koelewijn, Anne D.},
    title = {{SIPP} 2.0: Personalized musculoskeletal models from monocular images},
    year = {2026},
    publisher = {Zenodo},
    doi = {10.5281/zenodo.25290620},
    url = {https://github.com/biomac-group/sipp2},
}
```

The original SIPP paper:

```bibtex
@article{10.1371/journal.pone.0349886,
    doi = {10.1371/journal.pone.0349886},
    author = {Gambietz, Markus AND Azam, Putri Qistina AND Amon, Philipp AND Wechsler, Iris AND Hille, Eva Maria AND Menzel, Timo AND Ott, Tabea AND Botsch, Mario AND Braun, Matthias AND Miehling, Jörg AND McMahon, Katie L. AND Koelewijn, Anne D.},
    journal = {PLOS ONE},
    publisher = {Public Library of Science},
    title = {From body hulls to musculoskeletal models: Personalized inertial parameter estimation},
    year = {2026},
    month = {06},
    volume = {21},
    url = {https://doi.org/10.1371/journal.pone.0349886},
    pages = {1-18},
    number = {6},
}
```

SIPP 2.0 builds on third-party models and code whose licences or authors ask for credit. Publications that use SIPP 2.0 must also:

- cite **SMPL**: Loper et al., "SMPL: A Skinned Multi-Person Linear Model", SIGGRAPH Asia 2015 ([citation](https://smpl.is.tue.mpg.de/modellicense.html)), as its licence requires;
- cite **SKEL**: Keller et al., "From Skin to Skeleton: Towards Biomechanically Accurate 3D Digital Humans", SIGGRAPH Asia 2023 ([citation](https://skel.is.tue.mpg.de/license.html)), as its licence requires;
- cite **HIT**, the default tissue model: Keller et al., "HIT: Estimating Internal Human Implicit Tissues from the Body Surface", CVPR 2024 ([citation](https://github.com/MarilynKeller/HIT#citation)), as its authors ask;
- acknowledge **SAM 3D Body** ([repository](https://github.com/facebookresearch/sam-3d-body)) as the SAM License requires.

If you select the optional SOMA tissue model instead of HIT, cite **SOMA** in its place: Alvarado et al., "SOMA: From Surface Observations to Muscle Anatomy", ECCV 2026 ([citation](https://github.com/edualvarado/SOMA#citation)).

Please also cite, as good scientific practice, [MHR](https://github.com/facebookresearch/MHR), [MoGe](https://github.com/microsoft/MoGe) and [OpenSim](https://simtk.org/projects/opensim).

## Licence

The code written for SIPP 2.0 is MIT-licensed ([LICENSE](LICENSE)). Third-party code, models and data keep their own licences, several of them non-commercial only; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
