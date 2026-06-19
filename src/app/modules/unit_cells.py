import modules.stl_generator_pymesh as stl_gen
import pymesh
import numpy as np
import math

def get_cubic_unit_cell_ratios(support_length, cube_side_lenght, support_side_length):
    support_structure_volume = (3*(support_side_length*(support_length**2)))-(2*(support_length**3))
    cube_volume = (cube_side_lenght**3)
    unit_cell_max_volume = support_side_length**3

    print(f"Max Space volume: {unit_cell_max_volume} | Cube volume: {cube_volume} | Support only volume: {support_structure_volume} (ratio : {support_structure_volume/unit_cell_max_volume})")





import math

def calculate_support_side_length(f2_ratio, support_length):
    # Ensure f2_ratio and support_length are positive
    if f2_ratio <= 0 or support_length <= 0:
        raise ValueError("f2_ratio and support_length must be positive and greater than 0.")
    
    # We are solving the cubic equation for L (support_side_length) given w (support_length) and f2 (volume fraction):
    # f2 * L^3 - 3 * w^2 * L + 2 * w^3 = 0
    # Rearranged to depressed cubic t^3 + p*t + q = 0 with t=L:
    # L^3 - (3*w^2/f2) * L + (2*w^3/f2) = 0
    
    w = support_length
    p = -3 * (w**2) / f2_ratio
    q = 2 * (w**3) / f2_ratio
    
    # Discriminant Delta for t^3 + pt + q = 0 is (q/2)^2 + (p/3)^3
    # delta = (w^6/f2^2) - (w^6/f2^3) = (w^6/f2^3) * (f2 - 1)
    # Since f2 <= 1 usually, delta <= 0.
    
    delta = (q/2)**2 + (p/3)**3

    if delta >= 0:
        # 1 real root (Case f2 >= 1). Physically f2 should be <= 1.
        # If f2=1, delta=0.
        sqrt_delta = math.sqrt(delta)
        term1 = -q/2 + sqrt_delta
        term2 = -q/2 - sqrt_delta
        
        # Cube root preserving sign
        u = math.copysign(abs(term1)**(1/3), term1)
        v = math.copysign(abs(term2)**(1/3), term2)
        
        # For f2 >= 1, the positive root for L might be negative or undefined physically
        # (L < w is not a valid lattice).
        # However, we return the real root found.
        return u + v
    else:
        # 3 real roots (Case f2 < 1). This is the standard case.
        # Trigonometric solution for t^3 + pt + q = 0
        r = math.sqrt(-p/3)
        # cos_arg = -q/(2r^3). 
        # q/2 = w^3/f2. r = w/sqrt(f2). r^3 = w^3 / f2^1.5.
        # q/(2r^3) = (w^3/f2) / (w^3 / f2^1.5) = sqrt(f2).
        # cos(3*theta) = -q / (2 * sqrt(-(p/3)^3)) ... formula varies.
        # Standard: t_k = 2*sqrt(-p/3)*cos(...)
        # cos(3*alpha) = -q/2 * (sqrt(-3/p))^3 = -sqrt(f2).
        
        cos_arg = -math.sqrt(f2_ratio)
        # Clamp for floating point safety
        cos_arg = max(-1.0, min(1.0, cos_arg))
        
        phi = math.acos(cos_arg)
        
        # The correct root L > w corresponds to k=0
        return 2 * r * math.cos(phi / 3)


def calculate_support_thickness(f2_ratio, cell_size):
    # Solve for w (support_thickness) in 2*w^3 - 3*cell_size*w^2 + f2*cell_size^3 = 0
    # Let w = x. 2x^3 - 3Lx^2 + V = 0 where V = f2*L^3
    
    if f2_ratio <= 0: return 0.0
    if f2_ratio >= 1: return cell_size

    L = cell_size
    
    # We expect a root in [0, L]
    # Trigonometric solution for cubic equation (standard method)
    # 2w^3 - 3Lw^2 + f2 L^3 = 0
    # Divide by 2: w^3 - 1.5 L w^2 + 0.5 f2 L^3 = 0
    # Substitution w = t + 0.5 L
    # (t+L/2)^3 - 1.5 L (t+L/2)^2 + 0.5 f2 L^3 = 0
    # t^3 + 1.5Lt^2 + 0.75L^2t + 0.125L^3 - 1.5L(t^2 + Lt + 0.25L^2) + 0.5f2L^3 = 0
    # t^3 + (1.5L - 1.5L)t^2 + (0.75L^2 - 1.5L^2)t + (0.125L^3 - 0.375L^3 + 0.5f2L^3) = 0
    # t^3 - 0.75L^2 t + L^3(0.5f2 - 0.25) = 0
    
    # Depressed cubic: t^3 + pt + q = 0
    p = -0.75 * (L**2)
    q = (L**3) * (0.5 * f2_ratio - 0.25)
    
    # Discriminant delta = (q/2)^2 + (p/3)^3
    # p/3 = -0.25 L^2 = -L^2/4
    # (p/3)^3 = -L^6 / 64
    # q/2 = L^3 (0.25 f2 - 0.125)
    # (q/2)^2 = L^6 (0.25 f2 - 0.125)^2
    
    # For 0 <= f2 <= 1, delta is typically <= 0 (three real roots)
    
    r = math.sqrt(-p/3) # sqrt(L^2/4) = L/2
    
    # cos(3theta) = -q / (2r^3)
    # 2r^3 = 2 * (L/2)^3 = L^3/4
    # -q = -L^3(0.5f2 - 0.25) = L^3(0.25 - 0.5f2)
    # cos(3theta) = L^3(0.25 - 0.5f2) / (L^3/4) = 4(0.25 - 0.5f2) = 1 - 2f2
    
    cos_arg = 1.0 - 2.0 * f2_ratio
    cos_arg = max(-1.0, min(1.0, cos_arg))
    
    phi = math.acos(cos_arg)
    
    # Three roots for t:
    # t0 = 2r cos(phi/3)
    # t1 = 2r cos((phi+2pi)/3)
    # t2 = 2r cos((phi+4pi)/3)
    
    # w = t + L/2
    # w = L(cos(angle) + 0.5)
    
    # We need w in [0, L].
    # This corresponds to the root from cos((phi - 2pi)/3) based on previous derivation
    # equivalent to cos((phi + 4pi)/3)
    
    root_angle = (phi / 3) - (2 * math.pi / 3)
    w = L * (0.5 + math.cos(root_angle))
    
    return w


def calculate_mesh_volume(mesh):
    unique_faces = set()
    volume = 0.0

    for face in mesh.faces:
        # Sort the vertices within the face to check for duplicates
        sorted_face = tuple(sorted(face))

        # Skip this face if it's already in the set (i.e., it's a duplicate)
        if sorted_face in unique_faces:
            continue

        # Add the face to the set as we've now processed it
        unique_faces.add(sorted_face)

        # Calculate the signed volume of the tetrahedron formed by this face and the origin
        v0, v1, v2 = mesh.vertices[face]
        tetra_volume = np.dot(v0, np.cross(v1, v2)) / 6.0
        volume += tetra_volume

    return abs(volume)  # Return the absolute value to get the total volume


def generate_cubic_unit_cell(cubic_center: list = [0, 0, 0], support_length: int = 0, cube_side_lenght: float = 0.0, support_side_length: float = 0.0):
    # Unit cell based of the "A Highly Efficient Energy Harvesting Circuit Using Luneburg Lens"
    models = []

    # if(cube_side_lenght>support_length):
    # # # Make the initial center cube
    #     cube = stl_gen.generate_prism(x_lenght=cube_side_lenght, y_lenght=cube_side_lenght,
    #                                 z_lenght=cube_side_lenght, xyz_position=cubic_center)
    #     models.append(cube)
    
    # Then make all the 6 joints
    models.append(stl_gen.generate_prism(x_lenght=support_side_length, y_lenght=support_length,
                  z_lenght=support_length, xyz_position=[cubic_center[0], cubic_center[1], cubic_center[2]]))
    models.append(stl_gen.generate_prism(x_lenght=support_length, y_lenght=support_length,
                  z_lenght=support_side_length, xyz_position=[cubic_center[0], cubic_center[1], cubic_center[2]]))
    models.append(stl_gen.generate_prism(x_lenght=support_length, y_lenght=support_side_length,
                  z_lenght=support_length, xyz_position=[cubic_center[0], cubic_center[1], cubic_center[2]]))

    unit_cell = stl_gen.merge_models(models=models)

    volume = calculate_mesh_volume(unit_cell)
    print("Volume of the mesh:", volume)

    # We manually calculate the volume of each cell
    get_cubic_unit_cell_ratios(support_length=support_length,
                               support_side_length=support_side_length, cube_side_lenght=cube_side_lenght)

    return unit_cell


def generate_sphere_unit_cell(sphere_center: list = [0, 0, 0], support_length: int = 0, sphere_radius: int = 0):
    # Unit cell based of the "A Highly Efficient Energy Harvesting Circuit Using Luneburg Lens"

    # Make the initial center sphere
    sphere = stl_gen.generate_sphere(
        radius=sphere_radius, resolution=2, center=sphere_center)
    models = [sphere]
    # Then make all the 6 joints
    models.append(stl_gen.generate_prism(L=support_length, A=support_length, xyz_position=[
                  sphere_center[0]+sphere_radius, sphere_center[1], sphere_center[2]]))
    models.append(stl_gen.generate_prism(L=support_length, A=support_length, xyz_position=[
                  sphere_center[0]-sphere_radius, sphere_center[1], sphere_center[2]]))
    models.append(stl_gen.generate_prism(L=support_length, A=support_length, xyz_position=[
                  sphere_center[0], sphere_center[1]+sphere_radius, sphere_center[2]]))
    models.append(stl_gen.generate_prism(L=support_length, A=support_length, xyz_position=[
                  sphere_center[0], sphere_center[1]-sphere_radius, sphere_center[2]]))
    models.append(stl_gen.generate_prism(L=support_length, A=support_length, xyz_position=[
                  sphere_center[0], sphere_center[1], sphere_center[2]+sphere_radius]))
    models.append(stl_gen.generate_prism(L=support_length, A=support_length, xyz_position=[
                  sphere_center[0], sphere_center[1], sphere_center[2]-sphere_radius]))

    unit_cell = stl_gen.merge_models(models=models)
    return unit_cell