# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Intra-step fork of mujoco_warp's step (4.1.0) as tasks of a Warp task group, with mujoco_warp and Newton unchanged.

A stand-in for the ``mujoco_warp`` module is set on one SolverMuJoCo instance for the duration of a step; its
``step(m, d)`` replays ``mujoco_warp.step`` stage by stage. After kinematics, three chains are tasks of one group:

  con  : [collision] -> [com_vel] -> make_constraint   (geometry, tendon lengths, qvel)
  mass : crb -> tendon_armature                        (cinert, ten_J)
  vel  : transmission -> fwd_velocity -> fwd_actuation (cdof, ten_J, qvel, ctrl)

``mass`` may overlap ``con`` and ``vel``. ``vel`` follows ``con`` (a token): the equality rows of make_constraint read
``cvel`` and ``cdof_dot``, which fwd_velocity rewrites. What precedes the group (kinematics, Newton's own code) and
what follows it (sensors, factorization, solve, integrator) needs no task: a group starts after the work issued
before it and is followed by the work issued after it.
"""

import contextlib
import os

import warp as wp


class MjwForkShim:
    """Module stand-in, set as ``solver._mujoco_warp`` (instance attribute shadowing the class attribute)."""

    def __init__(self, mjw):
        self._mjw = mjw

    def __getattr__(self, name):  # everything else Newton asks of mujoco_warp
        return getattr(self._mjw, name)

    def step(self, m, d):
        mjw = self._mjw
        from mujoco_warp._src import constraint, forward, sensor, smooth
        from mujoco_warp._src.types import DisableBit, EnableBit, IntegratorType

        assert not (m.opt.enableflags & EnableBit.SLEEP), "fork written for sleep disabled"
        assert m.opt.integrator in (IntegratorType.EULER, IntegratorType.IMPLICITFAST, IntegratorType.IMPLICIT)
        assert not m.callback.control, "control callback: keep actuation in the join"
        forward.check_discrete(m)
        mjw.fwd_kinematics(m, d)
        eq_com_vel = forward.needs_eq_com_vel(m)  # connect/weld rows read cvel and cdof_dot
        cvel = wp.TaskToken()

        def con():
            with wp.ScopedTask(cvel.rw()):
                if m.opt.run_collision_detection:
                    mjw.collision(m, d)
                if eq_com_vel:
                    smooth.com_vel(m, d)
                constraint.make_constraint(m, d)
                wp.launch(
                    forward._check_overflow_builder(int(m.opt.warn_overflow)),
                    dim=d.nworld,
                    inputs=[d.nefc, d.nworld, d.naconmax, d.njmax, d.nacon, d.ncollision],
                    outputs=[d.overflow],
                )

        def mass():
            with wp.ScopedTask():
                smooth.crb(m, d)
                smooth.tendon_armature(m, d)

        with wp.ScopedTaskGroup():
            # MJW_FORK_ORDER=natural records the chains in program order (mass first) instead of con first
            for part in (mass, con) if os.environ.get("MJW_FORK_ORDER") == "natural" else (con, mass):
                part()
            with wp.ScopedTask(cvel.rw()):
                smooth.transmission(m, d)
                mjw.fwd_velocity(m, d, skip_com_vel=eq_com_vel)
                mjw.fwd_actuation(m, d)
        d.sensordata.zero_()
        sensor.sensor_pos(m, d)
        forward._energy_pos(m, d)
        sensor.sensor_vel(m, d)
        forward._energy_vel(m, d)
        mjw.fwd_acceleration(m, d, factorize=True)
        mjw.solve(m, d)
        if m.opt.run_rne_postconstraint or (
            not (m.opt.disableflags & DisableBit.SENSOR) and m.sensor_rne_postconstraint
        ):
            smooth.rne_postconstraint(m, d)
        sensor.sensor_acc(m, d, skip_rne_postconstraint=True)
        if m.opt.integrator == IntegratorType.EULER:
            mjw.euler(m, d)
        else:
            mjw.implicit(m, d)


@contextlib.contextmanager
def installed(solver):
    solver._mujoco_warp = MjwForkShim(type(solver)._mujoco_warp)
    try:
        yield
    finally:
        del solver._mujoco_warp
