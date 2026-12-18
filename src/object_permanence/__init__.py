"""Object Permanence Learner: ML library code.

Layering rule: nothing in this package may import the ``simulation`` package
or Blender's ``bpy``. The only contract between simulation and learning is the
on-disk dataset format (see ``docs/dataset_format.md``).
"""

__version__ = "0.0.1"
