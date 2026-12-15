# Steam Review Analysis

CSDS 438 High Performance Computing, Fall 2026

The main directory contains the scripts used to prepare the shared dataset. The individual analyses and their documentation are organized into separate folders. The instructions below describe how to generate the shared dataset.

## Data Preparation

Luke Cabral

The reviews were filtered by language and merged with the game metadata using Steam AppID. Reviews without matching game metadata were retained and flagged.

### Running on Markov

The Slurm job was configured for the csds438 account on the markov_cpu partition.

To submit the full merge:

    bash submit.sh full

To check the job status:

    bash status.sh

The source datasets and checksums are listed in sources.json. The Python dependencies are listed in requirements.txt.

The merged dataset is saved as individual Parquet files and a single compressed CSV.
