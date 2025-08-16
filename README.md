Uses Redis from Docker Image to manage argument queue and results to delegate arguments and overcome slow disk i/o

Designed to allow as many workers as needed to help search

Make sure to make logs dir for slurm output before starting the manager

Replace the get_data method in manager to change your data input

Hyperparam search is stored in `config.yaml` among other helpful items.

Info on model cacheing

make sure to manually create logs dir

Easy to rerun failed or accidentally skipped trains with skip completed

Once models are selected simply add ModelConfig objects back to queue and enable train_full + save

Always run `clean_run.sh` before running coordinator.
This removes any data that may create unexpected rusults and sets up fresh dir structure.
Note: you if it is taking a long time, this could be because you still have running processes.

```
apptainer exec docker://redis:alpine redis-cli -h $(cut -d: -f1 redis_connection.txt) -p $(cut -d: -f2 redis_connection.txt) llen model_queue
```


