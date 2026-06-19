import numpy as np
import modules.geometry as geometry
import modules.stl_generator_pymesh as stl_gen
import modules.unit_cells as unit_cells
import modules.permitivity_solver as permitivity_solver


def build_cells(sphere_radius: float, epsilon: float, support_length: float, cube_side_length: float):

    MIN_EPSILON = 1.2
    models = []
    half_models = []
    size = sphere_radius*2

    # We calulcate first the parameters of the cell structural integrety
    # This initial calculation might be for logging or debugging in the original code, 
    # but we will calculate per-cell now.
    
    for z in np.arange(-size/2, size/2, cube_side_length):
        for y in np.arange(-size/2, size/2, cube_side_length):
            for x in np.arange(-size/2, size/2, cube_side_length):
                if geometry.check_point_in_sphere(point=[x, y, z], radius=sphere_radius):
                    center_distance = (x**2 + y**2 + z**2)**0.5
                    
                    f2, f1 = permitivity_solver.get_ratio(
                        epsilon1=1, epsilon2=epsilon, min_epsilon=MIN_EPSILON, sphere_radius=sphere_radius, center_distance=center_distance)

                    # Calculate variable thickness for fixed cell size
                    w = unit_cells.calculate_support_thickness(f2_ratio=f2, cell_size=cube_side_length)
                    
                    # Ensure w is valid (not negative or > cell size)
                    w = max(0.001, min(cube_side_length, w)) # Avoid 0 thickness which might break mesh generation

                    model = unit_cells.generate_cubic_unit_cell(
                        cubic_center=[x, y, z],
                        support_length=w,
                        cube_side_lenght=0.0, # No central cube in this design
                        support_side_length=cube_side_length
                    )
                    models.append(model)
                    if x >= 0:
                        half_models.append(model)

    return models, half_models


def build_models(models: list, half_models: list, models_dir: str, filename: str):

    k = 10

    model = stl_gen.merge_models(models=models)
    model_scaled = stl_gen.scale_model(mesh=model, scale_factor=k)

    half_model = stl_gen.merge_models(models=half_models)
    half_model_scaled = stl_gen.scale_model(mesh=half_model, scale_factor=k)
    stl_gen.export_to_stl(
        mesh=model_scaled, filename=f"{models_dir}/{filename}.stl")
    stl_gen.export_to_stl(
        mesh=model_scaled, filename=f"{models_dir}/{filename}.obj")
    stl_gen.export_to_stl(mesh=half_model_scaled,
                          filename=f"{models_dir}/{filename}_cross.stl")