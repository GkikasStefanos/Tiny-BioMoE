# Tiny-BioMoE

**A Lightweight Embedding Model for Biosignal Analysis**

[Paper (ACM, open access)](https://dl.acm.org/doi/full/10.1145/3747327.3764788) · [DOI](https://doi.org/10.1145/3747327.3764788) · [arXiv](https://arxiv.org/abs/2507.21875) · [Hugging Face](https://huggingface.co/gkikasstefanos/Tiny-BioMoE)

Tiny-BioMoE is a lightweight embedding model for biosignal analysis, pre-trained on 4.4 M ECG, EMG and EEG representations via multi-task learning. It comprises two vision transformer encoders with 7.34 M parameters in total. The input is a visual representation of a biosignal, and the output is a 192-D embedding.

<p align="center">
  <img src="docs/input_output.png" alt="Input and output of Tiny-BioMoE" width="100%"/>
</p>

## Quick start

```bash
pip install -U torch torchvision transformers pillow
```

```python
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModel

device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModel.from_pretrained("gkikasstefanos/Tiny-BioMoE", trust_remote_code=True)
model = model.to(device).eval()

# the normalization is part of the model
to_tensor = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

img = Image.open("image.png").convert("RGB")  # visual representation of a biosignal
x = to_tensor(img).unsqueeze(0).to(device)    # [1, 3, 224, 224]

with torch.no_grad():
    emb = model(x)  # [1, 192]

print(emb.shape)
```

## Pre-training datasets

| Dataset         | Samples | Modality |
| --------------- | ------: | -------- |
| EEG-BST-SZ      |  1.20 M | EEG      |
| Silent-EMG      |  1.03 M | EMG      |
| ECG HBC Dataset |  2.16 M | ECG      |

## Results

In the [paper](https://dl.acm.org/doi/full/10.1145/3747327.3764788), Tiny-BioMoE was evaluated on automatic pain assessment as the downstream task. It was fine-tuned on the AI4Pain dataset for multi-class classification (No Pain, Low Pain and High Pain).

| Set        | Modality                       | Representation                            | Accuracy (%) |
| ---------- | ------------------------------ | ----------------------------------------- | -----------: |
| Validation | BVP                            | Scalogram                                 |        67.13 |
| Validation | EDA                            | Scalogram and recurrence plot             |        77.88 |
| Validation | Respiration                    | Scalogram                                 |        73.53 |
| Validation | SpO₂                           | Scalogram and recurrence plot             |        74.54 |
| Validation | BVP, EDA, respiration and SpO₂ | Scalogram, plus waveform for EDA and SpO₂ |        82.41 |
| Testing    | BVP, EDA, respiration and SpO₂ | Scalogram, plus waveform for EDA and SpO₂ |        54.89 |

## Model

|                  | Tiny-BioMoE                                 |
| ---------------- | ------------------------------------------- |
| **Input**        | Visual representation of a biosignal, 224 × 224 |
| **Output**       | 192-D embedding                             |
| **Parameters**   | 7.34 M                                      |
| **Compute**      | 3.04 GFLOPs                                 |
| **Pre-training** | 4.4 M ECG, EMG and EEG representations, multi-task learning |
| **Weights**      | [`model.safetensors`](https://huggingface.co/gkikasstefanos/Tiny-BioMoE/blob/main/model.safetensors), 30 MB, on Hugging Face |
| **Code**         | [`tinybiomoe.py`](tinybiomoe.py), PyTorch ≥ 2.0 |

<p align="center">
  <img src="docs/overview.png" alt="Overview of the Tiny-BioMoE architecture" width="49%"/>
  <img src="docs/encoders.png" alt="Architecture of Encoder-1 and Encoder-2" width="49%"/>
</p>

See also [PainFormer](https://github.com/GkikasStefanos/PainFormer), a vision foundation model for facial and biosignal analysis.

## Citation

```bibtex
@inproceedings{tiny_biomoe,
  author    = {Gkikas, Stefanos and Kyprakis, Ioannis and Tsiknakis, Manolis},
  title     = {Tiny-BioMoE: a Lightweight Embedding Model for Biosignal Analysis},
  booktitle = {Companion Proceedings of the 27th International Conference on Multimodal Interaction},
  series    = {ICMI '25 Companion},
  year      = {2025},
  pages     = {117--126},
  numpages  = {10},
  isbn      = {9798400720765},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  url       = {https://doi.org/10.1145/3747327.3764788},
  doi       = {10.1145/3747327.3764788}
}
```

## Licence

* Code & weights: **MIT Licence**, see [LICENSE](LICENSE).

## Contact

Email **Stefanos Gkikas:** gikasstefanos［at］gmail［dot］com
