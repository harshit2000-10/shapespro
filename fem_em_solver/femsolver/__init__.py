"""femsolver: a 3-D frequency-domain finite element solver for Maxwell's equations."""
from .assembly import assemble_volume
from .constants import C0
from .eigen import cavity_modes
from .mesh import TetMesh, box_mesh, grid_coords
from .postprocess import field_at_centroids, field_at_points
from .space import EdgeSpace
from .waveguide import RectMode, RectWaveguide, layered_sparams, rect_modes

__all__ = ["C0", "TetMesh", "box_mesh", "grid_coords", "EdgeSpace", "assemble_volume",
           "cavity_modes", "RectWaveguide", "RectMode", "rect_modes", "layered_sparams",
           "field_at_centroids", "field_at_points"]
