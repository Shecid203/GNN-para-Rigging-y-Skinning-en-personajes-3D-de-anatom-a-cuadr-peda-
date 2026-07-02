import bpy
import numpy as np
import os

# Asegúrate de tener seleccionada la malla antes de correr el script
obj = bpy.context.active_object

if obj and obj.type == 'MESH':
    mesh = obj.data
    print(f"--- Procesando objeto: {obj.name} ---")
    
    # Buscar la armadura conectada a través del modificador "ARMATURE"
    armature_obj = None
    for mod in obj.modifiers:
        if mod.type == 'ARMATURE' and mod.object:
            armature_obj = mod.object
            break
            
    if not armature_obj:
        print("ERROR: La malla seleccionada no tiene un modificador de Armadura activo.")
    else:
        print(f"Armadura encontrada: {armature_obj.name}")
        
        # 1. Matriz de Vértices aplicando transformaciones globales
        vertices = np.array([obj.matrix_world @ v.co for v in mesh.vertices], dtype=np.float32)
        
        # Forzar la geometría a triángulos puros (Ideal para GNNs)
        mesh.calc_loop_triangles()
        faces = np.array([t.vertices for t in mesh.loop_triangles], dtype=np.int32)
        
        # 2. Extraer Nombres y Posiciones Globales de los Joints
        joint_names = []
        joint_positions = []
        
        for bone in armature_obj.pose.bones:
            # Multiplicamos por la matriz del mundo de la armadura para tener coordenadas globales reales
            pos_global = armature_obj.matrix_world @ bone.head
            joint_positions.append(pos_global)
            joint_names.append(bone.name)
            
        joint_positions = np.array(joint_positions, dtype=np.float32)
        num_bones = len(joint_names)
        
        # 3. Matriz de Pesos (Rigging) GARANTIZANDO EL MISMO ORDEN DE HUESOS
        num_vertices = len(mesh.vertices)
        weights = np.zeros((num_vertices, num_bones), dtype=np.float32)
        
        # Crear un mapa rápido de: Nombre del Hueso -> Índice en la matriz
        bone_to_idx = {name: i for i, name in enumerate(joint_names)}
        
        # Crear un mapa de: Índice del Vertex Group -> Índice en la matriz de huesos
        group_to_matrix_idx = {}
        for vg in obj.vertex_groups:
            if vg.name in bone_to_idx:
                group_to_matrix_idx[vg.index] = bone_to_idx[vg.name]
        
        # Llenar la matriz de pesos de forma segura
        for v in mesh.vertices:
            for g in v.groups:
                if g.group in group_to_matrix_idx:
                    idx_hueso = group_to_matrix_idx[g.group]
                    weights[v.index, idx_hueso] = g.weight
        
        # Normalizar filas (Asegura matemáticamente que sumen 1.0 por seguridad)
        row_sums = weights.sum(axis=1, keepdims=True)
        # Evitar división por cero en vértices sueltos que no tengan pesos asignados
        weights = np.divide(weights, row_sums, out=np.zeros_like(weights), where=row_sums!=0)
        
        # === TU RUTA DE SALIDA ===
        ruta_salida = "D:/Documents/MIA/Tesis/Dataset/modelo_prueba.npz"
        
        # Asegurar que los directorios existan
        os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)
        
        # 4. GUARDAR EL ARCHIVO COMPRIMIDO .NPZ CON TODOS LOS COMPONENTES
        np.savez_compressed(
            ruta_salida, 
            v_template=vertices, 
            faces=faces, 
            joints=joint_positions,  # <-- ¡Vital para tu tesis!
            weights=weights
        )
        
        print(f"¡Proceso Exitoso!")
        print(f"- Vértices: {vertices.shape}")
        print(f"- Caras: {faces.shape}")
        print(f"- Joints: {joint_positions.shape}")
        print(f"- Pesos: {weights.shape}")
        print(f"Archivo guardado en: {ruta_salida}")

else:
    print("ERROR: Asegúrate de tener seleccionada la malla del personaje.")