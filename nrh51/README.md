# Steam Review Analysis
> nathaniel hahn

**env instructions**
I manage my env using pip and uv, the provided `reqs.txt` was designed for hpc usage with gpu nodes provided and may need adjustment depending on deployment.

run:
`uv venv`
then:
`uv pip install -r reqs.txt`


**Running Instructions**
1. replace the path in `to_parquet.py` with the csv Luke's code generates
2. adjust files path names in the rest of the files to match the output 
3. run `depth_analysis.py` to create the final parquet file needed

- Any file can be sucessfully run after this, allowing for results to be reproduced. 
- These can be run as slurm scripts, in singularity containers or direcly on compute nodes, depending on preference. 
