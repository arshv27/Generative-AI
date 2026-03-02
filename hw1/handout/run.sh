#! /bin/bash

python3 chargpt.py --model.rope=True --data.block_size=16 --trainer.max_iters=600




python3 chargpt.py --model.rope=True --data.block_size=16 --trainer.max_iters=200 --model.n_kv_head=1
python3 chargpt.py --model.rope=True --data.block_size=16 --trainer.max_iters=200 --model.n_kv_head=2
python3 chargpt.py --model.rope=True --data.block_size=16 --trainer.max_iters=200 --model.n_kv_head=3
python3 chargpt.py --model.rope=True --data.block_size=16 --trainer.max_iters=200 --model.n_kv_head=6