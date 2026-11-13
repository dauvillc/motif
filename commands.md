# Training

All commands below use H100 setups on JZ (`paths=jz`) with `dataloader.batch_size=2`.

## Deterministic self-supervised PI (`det_PI`)

PMW + infrared sources; PMW is masked and reconstructed deterministically (MSE).

```bash
python scripts/train.py experiment=det_PI model=motif_12b_d512 setup=jz_8xh100 paths=jz \
  dataloader.batch_size=2 wandb.name=det_PI
```

## Flow matching supervised GPM (`fm_PI_gpm`)

PMW + infrared sources; only GMI/GPM is masked and reconstructed via flow matching.

```bash
python scripts/train.py experiment=fm_PI_gpm model=motif_12b_d512 setup=jz_8xh100 paths=jz \
  dataloader.batch_size=2 wandb.name=fm_PI_gpm
```

## Flow matching self-supervised PMW (`fm_pmw`)

PMW 37/89 GHz channels only; self-supervised masking via flow matching.

```bash
python scripts/train.py experiment=fm_pmw model=motif_12b_d512 setup=jz_8xh100 paths=jz \
  dataloader.batch_size=2 wandb.name=fm_pmw
```

## Flow matching self-supervised PI (`fm_PI`)

PMW + infrared sources; PMW is masked and reconstructed via flow matching.

```bash
python scripts/train.py experiment=fm_PI model=motif_12b_d512 setup=jz_8xh100 paths=jz \
  dataloader.batch_size=2 wandb.name=fm_PI
```

## Compression study (`fm_gpm_comp_*`, 50 epochs, 1 node × 4 H100)

Supervised GPM reconstruction (`fm_gpm`) shortened to 50 epochs (`cosine_warmup_50epochs`),
varying input compression: patch size (4/8), values embedding dim (`model.dim` 512/256), and
anchor-points cross-source attention vs the standard backbone. Model, `patch_size`,
`dataloader.batch_size=2` (effective batch 2 × 4 GPUs = 8) and W&B name/group
(`fm_gpm_compression`) are baked into each experiment config; `paths=jz` is implied by the setup.

```bash
python scripts/train.py experiment=fm_gpm_comp_p4_d512 setup=jz_4xh100
python scripts/train.py experiment=fm_gpm_comp_p4_d256 setup=jz_4xh100
python scripts/train.py experiment=fm_gpm_comp_p8_d512 setup=jz_4xh100
python scripts/train.py experiment=fm_gpm_comp_p8_d256 setup=jz_4xh100
python scripts/train.py experiment=fm_gpm_comp_p4_d512_anchor setup=jz_4xh100
```

### Coordinates compression (`fm_gpm_comp_c*`)

Same recipe, values embedding fixed at patch 4 / dim 512; varies the coords pathway:
`coords_dim` 256 (baseline `fm_gpm_comp_p4_d512`) / 128 / 64 / 32, plus `fourier_avg`
coords encoding (Fourier features of the patch-average coordinate only, coords_dim 256).

```bash
python scripts/train.py experiment=fm_gpm_comp_p4_d512 setup=jz_4xh100  # baseline
python scripts/train.py experiment=fm_gpm_comp_c128 setup=jz_4xh100
python scripts/train.py experiment=fm_gpm_comp_c64 setup=jz_4xh100
python scripts/train.py experiment=fm_gpm_comp_c32 setup=jz_4xh100
python scripts/train.py experiment=fm_gpm_comp_cavg setup=jz_4xh100
```

### Perceiver latent bottleneck (`fm_gpm_comp_perc_*`)

Same recipe with the Perceiver backbone (`src/motif/models/perceiver/`): all source tokens are
compressed into a latent sequence (encoder cross-attention → 12 DiT blocks → decoder
cross-attention). Star sweep around (dim=512, n_latents=512): n_latents 128/256/512/1024 at
dim=512, plus dim=256 at n_latents=512. Embedding dims match the `fm_gpm_comp_p*` cells
(cond_dim/coords_dim 256).

```bash
python scripts/train.py experiment=fm_gpm_comp_perc_d512_l128 setup=jz_4xh100
python scripts/train.py experiment=fm_gpm_comp_perc_d512_l256 setup=jz_4xh100
python scripts/train.py experiment=fm_gpm_comp_perc_d512_l512 setup=jz_4xh100
python scripts/train.py experiment=fm_gpm_comp_perc_d512_l1024 setup=jz_4xh100
python scripts/train.py experiment=fm_gpm_comp_perc_d256_l512 setup=jz_4xh100
```

### Positional encoding: RoPE vs RPB (`fm_gpm_comp_rope`)

Same recipe as the `fm_gpm_comp_p4_d512` baseline (standard backbone, patch 4, dim 512, 50
epochs), but swaps relative positional bias for RoPE. RoPE rotates queries/keys by the raw
`(lat, lon, time)` coordinates, so the model config (`motif_12b_d512_rope`) also switches
`coords_encoding_method` from `fourier` to `avg_pool` (3 raw coord channels). Compare against the
existing RPB baseline `smoi3gc8`.

```bash
python scripts/train.py experiment=fm_gpm_comp_rope setup=jz_4xh100
```

# Make predictions

> Legacy examples below use old experiment runs and `configs/inference_cfg/` presets. Replace `run_id` and `inference_cfg` once new runs are trained with the `fm_ssl_*` / `fm_sup_*` experiments.

## Varying DT

```bash
python scripts/make_predictions.py run_id=wbcb3op6,p9aozl3n,0y7cjuuv,bi6i4jlj,c5aod4ae,5wwdx0gx inference_cfg=fm_gpm_dt1 split=val setup=jz_16xv100_2h +dataloader.batch_size=2  --multirun
```

## GPM DT6 on samples that contain at least 1 pmw and 1 infrared

```bash
python scripts/make_predictions.py run_id=0y7cjuuv,frlwvx27-3,4yspbbv7-4 inference_cfg=fm_gpm_PI_dt6 split=test setup=jz_16xv100_3h +dataloader.batch_size=2 --multirun
python scripts/make_predictions.py run_id=k2s7ctuk inference_cfg=det_gpm_PI_dt6 split=test setup=jz_16xv100_2h +dataloader.batch_size=2
```

## GPM DT6 on samples that contain at least 1 pmw and 1 infrared, sources in the past only

```bash
python scripts/make_predictions.py run_id=0y7cjuuv,frlwvx27-3,4yspbbv7-4 inference_cfg=fm_gpm_PI_dt6_past split=test setup=jz_16xv100_3h +dataloader.batch_size=2 --multirun
python scripts/make_predictions.py run_id=k2s7ctuk inference_cfg=det_gpm_PI_dt6_past split=test setup=jz_16xv100_2h +dataloader.batch_size=2
```

# Evaluation

> Legacy examples below; update `models` once predictions exist for the new training experiments.

## Varying training dt

```bash
python scripts/eval.py models="{1h: [wbcb3op6, gpm_dt1], 3h: [p9aozl3n, gpm_dt1], 6h: [0y7cjuuv, gpm_dt1], 9h: [bi6i4jlj, gpm_dt1], 12h: [c5aod4ae, gpm_dt1], 24h: [5wwdx0gx, gpm_dt1]}" eval_class="[quantitative]" eval_class.quantitative.xlabel="Training_time_window_length_$\\Delta_t$" +eval_name=fm_gpm_dt1_vary_dt setup=jz_cpu num_workers=39 split=val
```

## SSL Multi-source, keeping all vs keeping only one

```bash
python scripts/eval.py models="{All_sources: [frlwvx27-3, gpm_dt1_multi], Single_source: [frlwvx27-3, gpm_dt1_multi_keep_one]}" eval_class="[visual, quantitative, sources, spectrum]" +eval_name=fm_gpm_dt1_multi_source setup=jz_cpu num_workers=39 checks_strictness=targets_only
```

## Det vs FM, Microwave and Infrared

```bash
python scripts/eval.py models="{Deterministic: [k2s7ctuk, gpm_PI_dt6], Flow_matching: [4yspbbv7-4, gpm_PI_dt6]}" eval_class="[visual, quantitative, spectrum]" +eval_name=gpm_PI_dt6_fm_vs_det setup=jz_cpu num_workers=39 split=test
```

## Supervised microwave vs SSL microwave vs SSL infrared

```bash
python scripts/eval.py models="{Supervised__Microwave_only: [0y7cjuuv, gpm_PI_dt6], Self-supervised__Microwave_only: [frlwvx27-3, gpm_PI_dt6], Self-supervised__Microwave+Infrared: [4yspbbv7-4, gpm_PI_dt6]}" eval_class="[quantitative, spectrum, availability_metrics]" +eval_name=gpm_PI_dt6 setup=jz_cpu num_workers=39 split=test checks_strictness=targets_only
```

## Deterministic vs Supervised microwave vs SSL microwave vs SSL infrared

```bash
python scripts/eval.py models="{Deterministic__Self-supervised__Microwave+Infrared: [k2s7ctuk, gpm_PI_dt6], Supervised__Microwave_only: [0y7cjuuv, gpm_PI_dt6], Self-supervised__Microwave_only: [frlwvx27-3, gpm_PI_dt6], Self-supervised__Microwave+Infrared: [4yspbbv7-4, gpm_PI_dt6]}" eval_class="[quantitative, spectrum]" +eval_name=gpm_PI_dt6_with_det setup=jz_cpu num_workers=39 split=test checks_strictness=targets_only
```

## GPM DT6 Footprints

```bash
python scripts/eval.py models="{Supervised_Microwave_only: [0y7cjuuv, gpm_PI_dt6], Self-supervised__Microwave_only: [frlwvx27-3, gpm_PI_dt6], Self-supervised__Microwave+Infrared: [4yspbbv7-4, gpm_PI_dt6]}" eval_class="[footprint_map, visual]" +eval_name=gpm_dt6_footprints setup=jz_cpu_visu num_workers=39 split=test checks_strictness=targets_only +eval_class.inline_visual.sample_index=17 eval_class.footprint_map.sample_index=17

python scripts/eval.py models="{Deterministic: [k2s7ctuk, gpm_PI_dt6], Flow_matching: [4yspbbv7-4, gpm_PI_dt6]}" eval_class="[visual, footprint_map]" +eval_name=gpm_PI_dt6_fm_vs_det setup=jz_cpu num_workers=39 split=test +run_local=true +eval_class.inline_visual.sample_index=63 eval_class.footprint_map.sample_index=63
```

