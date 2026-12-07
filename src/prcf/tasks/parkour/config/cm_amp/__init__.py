"""Context-motion adaptive AMP for E1 parkour."""

TASK_ID = "PRCF-Parkour-E1-25DoF-CM-AMP"


def register_task():
    """Register CM-AMP explicitly, without coupling registration to the expert exporter."""
    from mjlab.rl.runner import MjlabOnPolicyRunner
    from mjlab.tasks.registry import list_tasks, register_mjlab_task

    from .env_cfgs import cm_amp_env_cfg
    from .rl_cfg import cm_amp_rl_cfg

    if TASK_ID not in list_tasks():
        register_mjlab_task(
            TASK_ID, cm_amp_env_cfg(), cm_amp_env_cfg(play=True), cm_amp_rl_cfg(), MjlabOnPolicyRunner,
        )
