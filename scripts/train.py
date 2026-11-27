import os
from datetime import timedelta
from pathlib import Path
from time import localtime, strftime
from typing import Any, cast

import hydra
import lightning.pytorch as pl
import submitit
import torch
from hydra.utils import instantiate
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint, ModelSummary
from lightning.pytorch.loggers import WandbLogger
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from motif.data.collate_fn import multi_source_collate_fn
from motif.utils.callbacks import UnusedParameterChecker
from motif.utils.cfg_utils import get_random_code
from motif.utils.checkpoints import load_experiment_cfg_from_checkpoint


class TrainJob(submitit.helpers.Checkpointable):
    def __init__(self, cfg: DictConfig):
        self.cfg = cfg

    def __call__(self):
        cfg = self.cfg
        resume_run_id = cfg["resume_run_id"] if "resume_run_id" in cfg else None
        # If a run is resuming, the resume_mode option can be set to either "resume" or "fine_tune".
        # By default, it is set to "resume".
        if resume_run_id:
            if "resume_mode" not in cfg:
                cfg["resume_mode"] = "resume"
            elif cfg["resume_mode"] not in ["resume", "fine_tune"]:
                raise ValueError(
                    f"Invalid resume mode: {cfg['resume_mode']}. "
                    "It must be either 'resume' or 'fine_tune'."
                )

            if cfg["resume_mode"] == "fine_tune":
                print("Fine-tuning run: ", resume_run_id)
                run_id = get_random_code()
            else:
                print("Resuming run: ", resume_run_id)
                # A resumed run keeps its run ID, so every requeued job writes to the same
                # checkpoint directory and the same W&B run. Lightning restores the checkpoint
                # callbacks' state from the checkpoint (the directory matches), so there is a
                # single run-wide "-best" checkpoint.
                # In offline mode each job still writes its own offline-run-*-<id> directory;
                # sync them in order with scripts/sync_wandb_run.py, which uses
                # `wandb sync --append` for every directory after the first.
                # Runs from before this change carry "-N" suffixes (one per resume); resuming
                # one of those continues under that suffixed ID.
                run_id = resume_run_id
            _, checkpoint_path = load_experiment_cfg_from_checkpoint(
                cfg["paths"]["checkpoints"], resume_run_id, best_or_latest="latest"
            )
        else:
            run_id = get_random_code()
        print("Run ID:", run_id)
        self.run_id = run_id

        # Seed everything
        pl.seed_everything(cfg["seed"], workers=True)

        # Create the training dataset and dataloader
        train_dataset = hydra.utils.instantiate(cfg["dataset"]["train"], _convert_="partial")
        train_dataloader = DataLoader(
            train_dataset,
            **cfg["dataloader"],
            shuffle=True,
            collate_fn=multi_source_collate_fn,
            drop_last=True,
        )
        # Create the validation dataset and dataloader
        val_dataset = hydra.utils.instantiate(cfg["dataset"]["val"], _convert_="partial")
        val_dataloader = DataLoader(
            val_dataset,
            **cfg["dataloader"],
            shuffle=False,
            collate_fn=multi_source_collate_fn,
            drop_last=True,
        )
        print("Train dataset size:", len(train_dataset))
        print("Validation dataset size:", len(val_dataset))
        # Create the validation directory if it does not exist
        val_dir = Path(cfg["paths"]["validation"]) / run_id
        val_dir.mkdir(parents=True, exist_ok=True)

        # Create the lightning module
        pl_module = instantiate(
            cfg["lightning_module"],
            train_dataset.sources,
            cfg,
            validation_dir=val_dir,
        )
        if resume_run_id:
            # The following snippet loads the weights of the checkpoint into the new
            # lightning module, but allowing new weights that are not in the checkpoint.
            # It also allows weights that are in the checkpoint but not in the new lightning
            # module to be ignored.
            # https://discuss.pytorch.org/t/how-to-load-part-of-pre-trained-model/1113/39
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)  # type: ignore
            former_dict = ckpt["state_dict"]
            # The user can add "+reset_output_layers=true" to the command line to reset the
            # output layers of the model. In this case, the output layers are not loaded from
            # the checkpoint.
            if "reset_output_layers" in cfg and cfg["reset_output_layers"]:
                former_dict = {k: v for k, v in former_dict.items() if "output_proj" not in k}
            pl_module.load_state_dict(former_dict, strict=cfg.get("load_state_strict", False))

        # Callbacks
        # Create the logs directory if it does not exist
        Path(cfg["paths"]["wandb_logs"]).mkdir(parents=True, exist_ok=True)
        # Create the logger
        logger = WandbLogger(
            **cfg["wandb"],
            log_model=False,
            config=cfg,
            id=run_id,
            resume="allow",
            dir=cfg["paths"]["wandb_logs"],
            save_dir=cfg["paths"]["wandb_logs"],
        )
        if resume_run_id and cfg["resume_mode"] == "resume":
            # Record where this segment restarts. scripts/sync_wandb_run.py drops the rows that
            # earlier segments logged from this step on (training that was redone here).
            logger.log_hyperparams(
                {
                    "resume_global_step": int(ckpt["global_step"]),
                    "resume_checkpoint": Path(checkpoint_path).name,
                }
            )

        print("Saving checkpoints to:", cfg["paths"]["checkpoints"])
        # Model checkpoint after every epoch if val_loss improves
        epoch_checkpoint_callback = ModelCheckpoint(
            dirpath=Path(cfg["paths"]["checkpoints"]) / run_id,
            filename=f"{run_id}-" + "{epoch}-{step}-best",
            monitor="val_loss",
            mode="min",
            save_top_k=1,
        )
        # Model checkpoint every 30 minutes
        ckpt_time_interval = cfg.get("checkpoint_time_interval", 30)  # in minutes
        time_checkpoint_callback = ModelCheckpoint(
            dirpath=Path(cfg["paths"]["checkpoints"]) / run_id,
            filename=f"{run_id}-" + "{epoch}-{step}",
            train_time_interval=timedelta(minutes=ckpt_time_interval),
            save_top_k=-1,  # Save all checkpoints
        )

        lr_monitor = LearningRateMonitor()
        model_summary = ModelSummary(max_depth=4)
        callbacks = [
            epoch_checkpoint_callback,
            time_checkpoint_callback,
            lr_monitor,
            model_summary,
        ]
        if cfg.get("check_unused_parameters", False):
            callbacks.append(UnusedParameterChecker())

        # Create the trainer
        # `cfg` was flattened via OmegaConf.to_object() in main(), so nested `_target_` configs
        # (e.g. trainer.strategy = DDPStrategy with an explicit process-group timeout) are not
        # auto-instantiated by Hydra; instantiate explicitly, same as dataset/lightning_module above.
        trainer_kwargs = dict(cfg["trainer"])
        strategy_cfg = trainer_kwargs.get("strategy")
        if isinstance(strategy_cfg, dict) and "_target_" in strategy_cfg:
            trainer_kwargs["strategy"] = instantiate(strategy_cfg)

        trainer = pl.Trainer(
            logger=logger,
            log_every_n_steps=100,
            callbacks=callbacks,
            deterministic=True,
            **trainer_kwargs,
        )

        # Train the model
        if resume_run_id and cfg["resume_mode"] == "resume":
            trainer.fit(
                pl_module,
                train_dataloader,
                val_dataloader,
                ckpt_path=checkpoint_path,  # type: ignore
                weights_only=False,
            )
        else:
            trainer.fit(pl_module, train_dataloader, val_dataloader)

    def checkpoint(self):
        """Called by submitit on SIGUSR1."""
        new_cfg = self.cfg.copy()
        new_cfg["resume_run_id"] = self.run_id
        new_cfg["resume_mode"] = "resume"
        return submitit.helpers.DelayedSubmission(TrainJob(new_cfg))


def _make_executor(cfg: dict[str, Any]) -> submitit.AutoExecutor:
    # Where submitit writes logs/stdout/err and its internal state
    folder: Path = Path("submitit") / (
        cfg["wandb"]["name"] + f"_{strftime('%Y%m%d_%H-%M-%S', localtime())}"
    )
    folder.mkdir(parents=True, exist_ok=True)

    # `AutoExecutor` only applies kwargs prefixed with the resolved cluster's name (`slurm` here) —
    # inject as `export` lines into the sbatch preamble so they reach every rank on every node.
    env_setup = [
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "export TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC=100000",
        f"export TORCH_NCCL_DEBUG_INFO_TEMP_FILE={(folder / 'nccl_trace_rank_').resolve()}",
    ]
    setup_cfg = dict(cfg["setup"])
    setup_cfg["slurm_setup"] = env_setup + list(setup_cfg.get("slurm_setup", []))

    ex = submitit.AutoExecutor(folder=str(folder), slurm_max_num_timeout=20)
    ex.update_parameters(**setup_cfg)
    return ex


@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(raw_cfg: DictConfig):
    # Enable the full errors in Hydra
    os.environ["HYDRA_FULL_ERROR"] = "1"

    OmegaConf.register_new_resolver("eval", eval)
    OmegaConf.register_new_resolver("nan", lambda: float("nan"))
    cfg = cast(dict[str, Any], OmegaConf.to_object(raw_cfg))

    # Linear LR scaling rule: scale by gradient accumulation factor so that
    # effective_lr = base_lr * accumulate_grad_batches.
    grad_accum = cfg.get("trainer", {}).get("accumulate_grad_batches", 1)
    if grad_accum > 1 and cfg.get("scale_lr_with_grad_accum", False):
        cfg["lr_scheduler"]["max_lr"] *= grad_accum
        cfg["lr_scheduler"]["min_lr"] *= grad_accum
        print(f"Gradient accumulation: {grad_accum}× — scaled max_lr to {cfg['lr_scheduler']['max_lr']:.2e}")

    # Create the job object and submit it to the auto executor.
    job = TrainJob(cfg)

    if cfg.get("run_local", False):
        # If not using submitit, we run the job directly.
        return job()
    else:
        executor = _make_executor(cfg)
        job = executor.submit(job)
        print(f"Submitted job {job.job_id}")
        return 0


if __name__ == "__main__":
    main()
