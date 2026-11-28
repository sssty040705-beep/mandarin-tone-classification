# Mandarin Tone Classification and Speech Representation

**Acoustic Representation Shapes Categorical-Like Mandarin Tone Identification and Cue Weighting in Neural Classifiers**

Tianyu Shao  
Shanghai Jiao Tong University

## 1. Research Overview

This project investigates how acoustic representations influence not only the classification accuracy of neural speech models, but also their decision-making strategies and resemblance to human speech perception.

Specifically, I examined whether linguistically informed representations could guide models towards learning more perceptually meaningful information.

## 2. Experimental Design

Three neural classifiers with the same Bi-GRU-based architecture and training settings were trained to distinguish Mandarin Tone 1 and Tone 2 using different input representations:

- F0-only: one-dimensional fundamental frequency contours.
- MFCC-only: 39-dimensional spectral features.
- Balanced MFCC+F0: combined representations with balanced feature-stream variance.

Drawing on experimental paradigms from human speech perception research, I evaluated the models through four complementary approaches:

- Classification accuracy on natural speech.
- Categorical-like identification along a manipulated F0 continuum.
- Cue-conflict experiments investigating acoustic cue weighting.
- Analysis of the geometry of models' internal representations.

## 3. Key Findings

| Input representation | Test accuracy |
|---|---:|
| F0-only | 99.7% |
| MFCC-only | 95.0% |
| Balanced MFCC+F0 | 98.9% |

Despite their high classification accuracies, the models exhibited substantially different decision-making strategies.

- The F0-only model exhibited categorical-perception-like behaviour, including a sharp identification boundary and enhanced representational discrimination near that boundary.
- The MFCC-only model showed little sensitivity to continuous F0 manipulation despite its high classification accuracy.
- When both acoustic cues were available, the balanced model followed F0 in 97.5% of cue-conflict trials.

These findings demonstrate that classification accuracy alone can conceal substantial differences in how models process speech, and highlight the potential of low-dimensional, linguistically informed representations.

## 4. Research Materials and Code

### Dataset Access

This project uses the Tone Perfect: Multimodal Database for Mandarin Chinese, developed by Michigan State University. The original audio files are not included in this repository.

To obtain the dataset:

1. Visit the official Tone Perfect website: https://d.lib.msu.edu/tone
2. Request a batch download through the data access request form, specifying your intended non-commercial research or educational use.
3. Once access is granted, download and extract the dataset.
4. Organise the Tone 1 and Tone 2 audio files into folders named `1/` and `2/`, respectively, in the project directory.

Please follow the dataset's terms of use and citation requirements.

### Running the Experiments

1. Install the required dependencies:

   `pip install -r requirements_tone_cp.txt`

2. Ensure that the `1/`, `2/` and `continuum_stimuli/` folders are located in the project directory.

3. Run the experimental script:

   `python tone_cp.py`

4. Numerical results and visualisations can be found in the `results/` directory.

The code has been successfully tested, and the experimental outputs are included in this repository for reference without requiring users to download the dataset or rerun the experiments.

## 5. Purpose of Access

This collection of research materials is provided in support of my application to the Designing Responsible NLP CDT at the University of Edinburgh, demonstrating my experience in computational modelling, controlled experimentation and interdisciplinary research methodology.

