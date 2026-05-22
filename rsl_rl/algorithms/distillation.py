# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# python
import os

# torch
import torch
import torch.nn as nn
import torch.optim as optim

# rsl-rl
from rsl_rl.modules import StudentTeacher, StudentTeacherRecurrent
from rsl_rl.storage import RolloutStorage


class Distillation:
    """Distillation algorithm for training a student model to mimic a teacher model."""

    policy: StudentTeacher | StudentTeacherRecurrent
    """The student teacher model."""

    def __init__(
        self,
        policy,
        num_learning_epochs=1,
        gradient_length=15,
        learning_rate=1e-3,
        loss_type="mse",
        max_grad_norm: float | None = None,
        device="cpu",
        # Distributed training parameters
        multi_gpu_cfg: dict | None = None,
    ):
        # device-related parameters
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None
        # Multi-GPU parameters
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        self.rnd = None  # TODO: remove when runner has a proper base class

        # distillation components
        self.policy = policy
        self.policy.to(self.device)
        self.storage = None  # initialized later
        self.optimizer = optim.Adam(self.policy.student.parameters(), lr=learning_rate)
        self.transition = RolloutStorage.Transition()
        self.last_hidden_states = None

        # distillation parameters
        self.num_learning_epochs = num_learning_epochs
        self.gradient_length = gradient_length
        self.learning_rate = learning_rate
        self.max_grad_norm = max_grad_norm
        self.finite_checks = os.environ.get("RSL_RL_DISTILL_FINITE_CHECKS", "0") == "1"

        # initialize the loss function
        if loss_type == "mse":
            self.loss_fn = nn.functional.mse_loss
        elif loss_type == "huber":
            self.loss_fn = nn.functional.huber_loss
        else:
            raise ValueError(f"Unknown loss type: {loss_type}. Supported types are: mse, huber")

        self.num_updates = 0

    def _assert_finite(self, name: str, tensor: torch.Tensor) -> None:
        if not self.finite_checks:
            return
        if torch.isfinite(tensor).all():
            return

        finite_mask = torch.isfinite(tensor)
        bad_count = int((~finite_mask).sum().item())
        bad_indices = torch.nonzero(~finite_mask, as_tuple=False)
        first_bad = bad_indices[:8].detach().cpu().tolist()
        finite_values = tensor[finite_mask]
        if finite_values.numel() > 0:
            finite_min = float(finite_values.min().detach().cpu().item())
            finite_max = float(finite_values.max().detach().cpu().item())
        else:
            finite_min = float("nan")
            finite_max = float("nan")
        raise FloatingPointError(
            f"Non-finite tensor in Distillation.{name}: "
            f"rank={self.gpu_global_rank}, update={self.num_updates}, "
            f"shape={tuple(tensor.shape)}, bad_count={bad_count}, "
            f"first_bad_indices={first_bad}, finite_min={finite_min}, finite_max={finite_max}"
        )

    def _assert_student_gradients_finite(self) -> None:
        if not self.finite_checks:
            return

        total_norm_sq = torch.zeros((), device=self.device, dtype=torch.float64)
        max_abs = -1.0
        max_name = None
        max_shape = None
        for name, param in self.policy.student.named_parameters():
            grad = param.grad
            if grad is None:
                continue
            finite_mask = torch.isfinite(grad)
            if not finite_mask.all():
                bad_count = int((~finite_mask).sum().item())
                bad_indices = torch.nonzero(~finite_mask, as_tuple=False)
                first_bad = bad_indices[:8].detach().cpu().tolist()
                finite_values = grad[finite_mask]
                if finite_values.numel() > 0:
                    finite_min = float(finite_values.min().detach().cpu().item())
                    finite_max = float(finite_values.max().detach().cpu().item())
                else:
                    finite_min = float("nan")
                    finite_max = float("nan")
                raise FloatingPointError(
                    f"Non-finite gradient in Distillation.update: "
                    f"rank={self.gpu_global_rank}, update={self.num_updates}, "
                    f"param={name}, shape={tuple(grad.shape)}, bad_count={bad_count}, "
                    f"first_bad_indices={first_bad}, finite_min={finite_min}, finite_max={finite_max}"
                )

            grad_abs_max = float(grad.detach().abs().max().cpu().item())
            if grad_abs_max > max_abs:
                max_abs = grad_abs_max
                max_name = name
                max_shape = tuple(grad.shape)
            grad64 = grad.detach().to(dtype=torch.float64)
            total_norm_sq = total_norm_sq + torch.sum(grad64 * grad64)

        total_norm = torch.sqrt(total_norm_sq)
        self._assert_finite("update.grad_norm_float64", total_norm)
        total_norm_value = float(total_norm.detach().cpu().item())
        if total_norm_value > 1.0e12:
            raise FloatingPointError(
                f"Exploding gradient norm in Distillation.update: "
                f"rank={self.gpu_global_rank}, update={self.num_updates}, "
                f"grad_norm_float64={total_norm_value}, max_abs_grad={max_abs}, "
                f"max_abs_param={max_name}, max_abs_shape={max_shape}"
            )

    def init_storage(
        self, training_type, num_envs, num_transitions_per_env, student_obs_shape, teacher_obs_shape, actions_shape
    ):
        # create rollout storage
        self.storage = RolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            student_obs_shape,
            teacher_obs_shape,
            actions_shape,
            None,
            self.device,
        )

    def act(self, obs, teacher_obs):
        self._assert_finite("act.obs", obs)
        self._assert_finite("act.teacher_obs", teacher_obs)
        # compute the actions
        actions = self.policy.act(obs)
        privileged_actions = self.policy.evaluate(teacher_obs)
        self._assert_finite("act.student_actions", actions)
        self._assert_finite("act.teacher_actions", privileged_actions)
        self.transition.actions = actions.detach()
        self.transition.privileged_actions = privileged_actions.detach()
        # record the observations
        self.transition.observations = obs
        self.transition.privileged_observations = teacher_obs
        return self.transition.actions

    def process_env_step(self, rewards, dones, infos):
        # record the rewards and dones
        self.transition.rewards = rewards
        self.transition.dones = dones
        # record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def update(self):
        self.num_updates += 1
        mean_behavior_loss = 0
        loss = 0
        cnt = 0

        for epoch in range(self.num_learning_epochs):
            self.policy.reset(hidden_states=self.last_hidden_states)
            self.policy.detach_hidden_states()
            for obs, _, _, privileged_actions, dones in self.storage.generator():
                self._assert_finite("update.obs", obs)
                self._assert_finite("update.privileged_actions", privileged_actions)

                # inference the student for gradient computation
                actions = self.policy.act_inference(obs)
                self._assert_finite("update.student_actions", actions)

                # behavior cloning loss
                behavior_loss = self.loss_fn(actions, privileged_actions)
                self._assert_finite("update.behavior_loss", behavior_loss)

                # total loss
                loss = loss + behavior_loss
                mean_behavior_loss += behavior_loss.item()
                cnt += 1

                # gradient step
                if cnt % self.gradient_length == 0:
                    self.optimizer.zero_grad()
                    loss.backward()
                    if self.is_multi_gpu:
                        self.reduce_parameters()
                    self._assert_student_gradients_finite()
                    if self.max_grad_norm is not None:
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            self.policy.student.parameters(),
                            self.max_grad_norm,
                            error_if_nonfinite=True,
                        )
                        self._assert_finite("update.grad_norm", grad_norm)
                    self.optimizer.step()
                    self.policy.detach_hidden_states()
                    loss = 0

                # reset dones
                self.policy.reset(dones.view(-1))
                self.policy.detach_hidden_states(dones.view(-1))

        mean_behavior_loss /= cnt
        self.storage.clear()
        self.last_hidden_states = self.policy.get_hidden_states()
        self.policy.detach_hidden_states()

        # construct the loss dictionary
        loss_dict = {"behavior": mean_behavior_loss}

        return loss_dict

    """
    Helper functions
    """

    def broadcast_parameters(self):
        """Broadcast model parameters to all GPUs."""
        # obtain the model parameters on current GPU
        model_params = [self.policy.state_dict()]
        # broadcast the model parameters
        torch.distributed.broadcast_object_list(model_params, src=0)
        # load the model parameters on all GPUs from source GPU
        self.policy.load_state_dict(model_params[0])

    def reduce_parameters(self):
        """Collect gradients from all GPUs and average them.

        This function is called after the backward pass to synchronize the gradients across all GPUs.
        """
        # Create a tensor to store the gradients
        grads = [param.grad.view(-1) for param in self.policy.parameters() if param.grad is not None]
        all_grads = torch.cat(grads)
        # Average the gradients across all GPUs
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size
        # Update the gradients for all parameters with the reduced gradients
        offset = 0
        for param in self.policy.parameters():
            if param.grad is not None:
                numel = param.numel()
                # copy data back from shared buffer
                param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad.data))
                # update the offset for the next parameter
                offset += numel
