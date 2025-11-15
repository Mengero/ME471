import numpy as np

# Node coordinates
nodes = {
    1: [0.0, 0.0],
    2: [3.33, 0.0],
    3: [6.66, 0.0],
    4: [10.0, 0.0],

    5: [0.0, 2.5],
    6: [3.33, 2.5],
    7: [6.66, 2.5],
    
    8: [0.0, 5.0],
    9: [3.33, 5.0],
    10: [10.0, 5.0]
}
elements = {
    1: [1, 2, 6, 5],
    2: [2, 3, 7, 6],
    3: [3, 4, 10, 7],
    4: [5, 6, 9, 8],
    5: [6, 7, 10, 9]
}

# Material properties
E = 1000.0  # Elastic modulus in MPa
nu = 0.3    # Poisson's ratio

def get_E_matrix_plane_stress(E_modulus, nu):
    factor = E_modulus / (1 - nu**2)
    E_mat = factor * np.array([
        [1.0,  nu,   0.0],
        [nu,   1.0,  0.0],
        [0.0,  0.0,  (1-nu)/2.0]
    ])
    return E_mat

E_matrix = get_E_matrix_plane_stress(E, nu)

# Load information
loads = {
    4: [60 - 60*3.5/5, 0.0], 
    8: [0.0, 100*3.33/2],
    9: [0.0, 100*3.33/2 + 6.66*100/2],
    10: [60*3.5/5, 100*6.66/2]
}

# Shape functions
def N1(xi, eta):
    return 0.25 * (1 - xi) * (1 - eta)

def N2(xi, eta):
    return 0.25 * (1 + xi) * (1 - eta)

def N3(xi, eta):
    return 0.25 * (1 + xi) * (1 + eta)

def N4(xi, eta):
    return 0.25 * (1 - xi) * (1 + eta)

def dN1_dxi(xi, eta):
    return -0.25 * (1 - eta)

def dN2_dxi(xi, eta):
    return 0.25 * (1 - eta)

def dN3_dxi(xi, eta):
    return 0.25 * (1 + eta)

def dN4_dxi(xi, eta):
    return -0.25 * (1 + eta)

def dN1_deta(xi, eta):
    return -0.25 * (1 - xi)

def dN2_deta(xi, eta):
    return -0.25 * (1 + xi)

def dN3_deta(xi, eta):
    return 0.25 * (1 + xi)

def dN4_deta(xi, eta):
    return 0.25 * (1 - xi)

# Jacobian
def compute_jacobian(x1, y1, x2, y2, x3, y3, x4, y4, xi, eta):
    dx_dxi = (x1 * dN1_dxi(xi, eta) + x2 * dN2_dxi(xi, eta) + 
              x3 * dN3_dxi(xi, eta) + x4 * dN4_dxi(xi, eta))
    dy_dxi = (y1 * dN1_dxi(xi, eta) + y2 * dN2_dxi(xi, eta) + 
              y3 * dN3_dxi(xi, eta) + y4 * dN4_dxi(xi, eta))
    dx_deta = (x1 * dN1_deta(xi, eta) + x2 * dN2_deta(xi, eta) + 
               x3 * dN3_deta(xi, eta) + x4 * dN4_deta(xi, eta))
    dy_deta = (y1 * dN1_deta(xi, eta) + y2 * dN2_deta(xi, eta) + 
               y3 * dN3_deta(xi, eta) + y4 * dN4_deta(xi, eta))
    
    J = np.array([[dx_dxi, dy_dxi],
                  [dx_deta, dy_deta]])
    det_J = dx_dxi * dy_deta - dx_deta * dy_dxi
    return J, det_J

def compute_B_matrix_elasticity(x1, y1, x2, y2, x3, y3, x4, y4, xi, eta):
    J, det_J = compute_jacobian(x1, y1, x2, y2, x3, y3, x4, y4, xi, eta)
    J_inv = np.linalg.inv(J)
    
    dN_dxi = np.array([dN1_dxi(xi, eta), dN2_dxi(xi, eta), 
                       dN3_dxi(xi, eta), dN4_dxi(xi, eta)])
    dN_deta = np.array([dN1_deta(xi, eta), dN2_deta(xi, eta), 
                        dN3_deta(xi, eta), dN4_deta(xi, eta)])
    
    dN_dx = np.zeros(4)
    dN_dy = np.zeros(4)
    
    for i in range(4):
        dN_natural = np.array([dN_dxi[i], dN_deta[i]])
        dN_physical = J_inv @ dN_natural
        dN_dx[i] = dN_physical[0]
        dN_dy[i] = dN_physical[1]
    
    B = np.zeros((3, 8))
    for i in range(4):
        col = 2 * i
        B[0, col] = dN_dx[i]
        B[0, col+1] = 0.0
        B[1, col] = 0.0
        B[1, col+1] = dN_dy[i]
        B[2, col] = dN_dy[i]
        B[2, col+1] = dN_dx[i]
    
    return B, J, det_J

def compute_element_stiffness_elasticity(elem_id, E_mat):
    elem_nodes = elements[elem_id]
    x1, y1 = nodes[elem_nodes[0]]
    x2, y2 = nodes[elem_nodes[1]]
    x3, y3 = nodes[elem_nodes[2]]
    x4, y4 = nodes[elem_nodes[3]]
    
    gp = 1.0 / np.sqrt(3.0)
    gauss_points = [(-gp, -gp), (gp, -gp), (gp, gp), (-gp, gp)]
    K_e = np.zeros((8, 8))
    
    for i, (xi, eta) in enumerate(gauss_points):
        B, J, det_J = compute_B_matrix_elasticity(x1, y1, x2, y2, x3, y3, x4, y4, xi, eta)
        K_e += (B.T @ E_mat @ B) * det_J
    
    return K_e

def assemble_global_stiffness(E_mat):
    num_dofs = len(nodes) * 2
    K_global = np.zeros((num_dofs, num_dofs))
    
    for elem_id in elements.keys():
        K_e = compute_element_stiffness_elasticity(elem_id, E_mat)
        elem_nodes = elements[elem_id]
        
        elem_dofs = []
        for node_id in elem_nodes:
            elem_dofs.append(2 * (node_id - 1))
            elem_dofs.append(2 * (node_id - 1) + 1)
        
        for i in range(8):
            global_i = elem_dofs[i]
            for j in range(8):
                global_j = elem_dofs[j]
                K_global[global_i, global_j] += K_e[i, j]
    
    return K_global, num_dofs

def assemble_force_vector():  
    num_dofs = len(nodes) * 2
    R = np.zeros(num_dofs)
    
    for node_id, force in loads.items():
        fx, fy = force
        dof_x = 2 * (node_id - 1)
        dof_y = 2 * (node_id - 1) + 1
        R[dof_x] = fx
        R[dof_y] = fy
    
    return R

def apply_boundary_conditions(K, R):
    K_mod = K.copy()
    R_mod = R.copy()
    
    constrained_dofs = []
    constrained_dofs.extend([0, 1])
    constrained_dofs.append(3)
    constrained_dofs.append(5)
    constrained_dofs.append(7)
    constrained_dofs.append(8)
    constrained_dofs.append(14)
    
    for dof in constrained_dofs:
        K_mod[dof, :] = 0.0
        K_mod[:, dof] = 0.0
        K_mod[dof, dof] = 1.0
        R_mod[dof] = 0.0
    
    return K_mod, R_mod, constrained_dofs

def solve_displacements(K, R):
    u = np.linalg.solve(K, R)
    return u

# Main execution
K_global, num_dofs = assemble_global_stiffness(E_matrix)
R = assemble_force_vector()
K_bc, R_bc, constrained_dofs = apply_boundary_conditions(K_global, R)
displacement = solve_displacements(K_bc, R_bc)

# Display results
print("="*80)
print("NODAL DISPLACEMENTS")
print("="*80)
print(f"\n{'Node':<6} {'u (mm)':<15} {'v (mm)':<15} {'|displacement| (mm)':<20}")
print("-"*60)

num_nodes = len(displacement) // 2
for node_id in range(1, num_nodes + 1):
    dof_u = 2 * (node_id - 1)
    dof_v = 2 * (node_id - 1) + 1
    u_disp = displacement[dof_u]
    v_disp = displacement[dof_v]
    magnitude = np.sqrt(u_disp**2 + v_disp**2)
    print(f"{node_id:<6} {u_disp:<15.6f} {v_disp:<15.6f} {magnitude:<20.6f}")

print("="*80)

