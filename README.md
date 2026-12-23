# Selective state-space model from scratch

A Mamba-style selective SSM layer in plain PyTorch, with a parallel scan instead of a time loop, tested on a task that isolates what "selective" buys: remembering a few symbols hidden in noise.

![Two models repeating the hidden symbols](results/hero.gif)

*Ten unselected test sequences of 128 tokens, twice the training length. Both models read the same stream; the selective one repeats 99.9 % of the symbols, the time-invariant one 44.5 % (256 sequences, seed 1).*

## Results

![Accuracy during training and at other lengths](results/copying.png)

Six symbols (8 classes) are placed at random positions in a stream of noise tokens. After the stream the model must output them in order. Models are trained at length 64 only and tested at lengths 32 to 512. Mean token accuracy over 3 seeds, chance is 12.5 %:

| Mixer | Parameters | 32 | **64 (train)** | 128 | 256 | 512 | Training time per run |
|---|---|---|---|---|---|---|---|
| Selective SSM | 67,594 | 99.1 % | 99.8 % | 97.7 % | 75.6 % | 49.0 % | ~39 min |
| Same SSM, not selective | 61,482 | 57.3 % | 82.6 % | 42.5 % | 19.2 % | 15.0 % | ~37 min |
| Causal attention | 101,386 | 51.0 % | 100 % | 18.2 % | 15.3 % | 13.3 % | ~1.3 min |
| LSTM | 216,842 | 99.2 % | 99.9 % | 99.3 % | 86.9 % | 51.2 % | ~2 min |

- **Selectivity is what makes the SSM work here.** Freezing the step size, B and C to learned constants changes 9 % of the parameters and drops accuracy at the training length from 99.8 % to 82.6 %. A time-invariant layer cannot choose which inputs to store.
- **The LSTM is the strongest model on this task.** Its gates solve the same problem and it extrapolates slightly better, with about 3 times the parameters. The selective SSM is competitive, not better.
- **Attention solves the training length perfectly and does not transfer.** It uses fixed sinusoidal positions and the read-out always starts at position 64 in training. The likely cause is that it ties the answer to absolute positions; I have not tested relative or rotary encodings, which may behave differently.
- **Seeds disagree at long lengths.** At length 512 the selective SSM ranges from 33 % to 67 %.

## How it works

The layer discretises a diagonal linear system `h' = A h + B u`:

```
h_t = exp(-dt_t * a) * h_{t-1} + dt_t * b_t * u_t
y_t = <c_t, h_t> + skip * u_t
```

`a` is learned and positive, so the state always decays. In the selective layer `dt_t`, `b_t` and `c_t` are computed from the input: a small `dt_t` keeps memory and ignores the token, a large one overwrites it.

The trained model uses this less simply than the picture suggests. Averaged over channels, the step size is almost the same for symbols and noise (0.033 against 0.029 in layer 1, 0.062 against 0.068 in layer 2). Selection may sit in single channels, in `b_t` and `c_t`, or in the output gate; this was not traced further.

The recurrence is solved by recursive doubling (`scan` in `ssm/layers.py`). After k rounds each position holds the contribution of the last 2^k inputs, so a sequence of length T needs log2(T) sequential steps. Working with log-decay that is never positive avoids overflow.

## Run

```
pip install -r requirements.txt
python experiment.py      # about 4 hours on a laptop CPU, almost all in the two SSMs
python record.py          # retrains two models of seed 1 and saves their weights (already in results/)
python visualise.py       # redraws the figures from results/
python -m pytest
```

The tests check the scan against the plain recurrence and check that every mixer is causal.

## Limitations

- **It is slow on CPU.** Doubling does O(T log T) work and stores all states, so a run takes about 20 times longer than the LSTM. There is no custom kernel; wall-clock comparisons say nothing about optimised implementations.
- One synthetic task, small models (width 64, 2 layers), 2,000 steps, one shared learning rate. Parameter counts are not matched. The non-selective model was still improving slowly when training stopped.
- The input term uses the simplified `dt * b` discretisation rather than the exact zero-order hold.

## References

- Gu and Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, 2023.
- Gu et al., *On the Parameterization and Initialization of Diagonal State Space Models*, NeurIPS 2022.
