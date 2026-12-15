# Data Preparation
Luke Cabral

The reviews were filtered by language and merged with the game metadata using Steam AppID.

## Running on Markov

The Slurm job was configured for the csds438 account on the markov_cpu partition.

To submit the full merge:

    bash submit.sh full

To check the job status:

    bash status.sh

The source datasets and checksums are listed in sources.json. The merged dataset is saved as individual Parquet files and a single compressed CSV.