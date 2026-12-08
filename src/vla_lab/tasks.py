"""LIBERO Spatial task order 0, checked against the upstream benchmark registry.

Source: https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/benchmark/libero_suite_task_map.py
Runtime evaluation also verifies every instruction against the installed registry.
"""

SPATIAL_TASKS = [
    "pick up the black bowl between the plate and the ramekin and place it on the plate",
    "pick up the black bowl next to the ramekin and place it on the plate",
    "pick up the black bowl from table center and place it on the plate",
    "pick up the black bowl on the cookie box and place it on the plate",
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate",
    "pick up the black bowl on the ramekin and place it on the plate",
    "pick up the black bowl next to the cookie box and place it on the plate",
    "pick up the black bowl on the stove and place it on the plate",
    "pick up the black bowl next to the plate and place it on the plate",
    "pick up the black bowl on the wooden cabinet and place it on the plate",
]


def suite_tasks(suite):
    if suite != "libero_spatial":
        raise ValueError(
            "This study currently supports libero_spatial; add and verify a mapping for other suites."
        )
    return SPATIAL_TASKS
