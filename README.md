# Logical Explanations for Decision Tree Models by Answer Set Programming

## Supported models and methods

|                         | Sufficient | Contrastive | Majority | Tree-specific |
|-------------------------|------------|-------------|----------|---------------|
| Decision Tree (sklearn) | ✅          | ✅           | n/a      | n/a           |
| Random Forest (sklearn) | ✅          | ✅           | ✅        | n/a           |
| XGBoost                 |            |             | n/a      | ✅             |


Intuitively,

Sufficient explanation: explains why the model made the prediction

Contrastive explanation: explains what needs to change for the prediction to flip

Majority explanation: explains the majority voting of random forest

Tree-specific explanation: explains the best- and worst-case explanations for boosted trees

For more details please refer to the arXiv paper linked below.

## Dependencies

You need both of the following for this to work

* clingo https://potassco.org/clingo/
* WASP https://alviano.github.io/wasp/

Additionally, if you want to run the experiments you need PyXAI.

* PyXAI http://www.cril.univ-artois.fr/pyxai/

### Docker container

Files for building Docker images can be found at `Dockerfile` (amd64) and `Dockerfile_mac` (arm64).  
This Docker image is meant for development purposes, so it has no specific entrypoints and you are expected to ssh into it.

## Publication

A. Takemura, M. Otani and K. Inoue: Formally Explaining Decision Tree Models with Answer Set Programming. Technical Communications (EPTCS). The 41st International Conference on Logic Programming (ICLP'25). 2025.

## LICENSE

MIT (for the original contributions of this repository)

For the dependencies please refer to their respective license(s). This repository contains some fragments from other repository (https://github.com/atakemura/treetap) of the same author.
