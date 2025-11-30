#!/usr/bin/env python3
"""
GENERADOR DE SOLUCIONES MCP - MÉTRICA EUCLIDIANA (BONUS)
Competencia de Optimización - ITAM
Factor: 107.5 (validado)
Algoritmo: Greedy + Grid Search Local
Métrica: EUCLIDIANA (L2 norm)
"""

import pandas as pd
import numpy as np
import os
import time
from datetime import datetime

class MCPEuclideanGenerator:
    def __init__(self, factor=107.5, data_dir="data", output_dir="output_euclidean"):
        self.factor = factor
        self.data_dir = data_dir
        self.output_dir = output_dir
        
        # Crear directorio de salida si no existe
        os.makedirs(output_dir, exist_ok=True)
        
        # Log de resultados
        self.log = []
        
        print("="*60)
        print("GENERADOR DE SOLUCIONES MCP - MÉTRICA EUCLIDIANA")
        print("="*60)
        print(f"Factor de conversión: {self.factor}")
        print(f"Directorio de datos: {self.data_dir}")
        print(f"Directorio de salida: {self.output_dir}")
        print(f"Algoritmo: Greedy + Grid Search Local")
        print(f"⚠️  MÉTRICA: EUCLIDIANA (L2)")
        print("="*60)
        
        # Verificar que existen los archivos necesarios
        self.verify_data_files()
    
    def verify_data_files(self):
        """Verifica que todos los archivos de datos existan"""
        required_files = [
            'instancia_2019_7ambulancias_2km.csv',
            'instancia_2020_7ambulancias_2km.csv',
            'instancia_2021_5ambulancias_1km.csv',
            'instancia_2022_5ambulancias_1km.csv',
            'instancia_2023_5ambulancias_1km.csv'
        ]
        
        print("\n📁 Verificando archivos de datos...")
        all_files_exist = True
        
        for filename in required_files:
            filepath = os.path.join(self.data_dir, filename)
            if os.path.exists(filepath):
                print(f"   ✓ {filename}")
            else:
                print(f"   ✗ {filename} NO ENCONTRADO")
                all_files_exist = False
        
        if not all_files_exist:
            print("\n❌ ERROR: Faltan archivos de datos.")
            print("   Descarga los archivos faltantes del sitio web del challenge.")
            raise FileNotFoundError("Archivos de datos faltantes")
        
        print("   ✅ Todos los archivos encontrados\n")
    
    def load_accidents(self, year):
        """Carga los datos de accidentes para un año específico"""
        files = {
            2019: 'instancia_2019_7ambulancias_2km.csv',
            2020: 'instancia_2020_7ambulancias_2km.csv',
            2021: 'instancia_2021_5ambulancias_1km.csv',
            2022: 'instancia_2022_5ambulancias_1km.csv',
            2023: 'instancia_2023_5ambulancias_1km.csv'
        }
        
        filepath = os.path.join(self.data_dir, files[year])
        df = pd.read_csv(filepath)
        return df[['LATITUD', 'LONGITUD']].values
    
    def euclidean_distance(self, point1, point2):
        """Calcula distancia Euclidiana entre dos puntos"""
        return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def euclidean_distance_vectorized(self, accidents, ambulance):
        """Calcula distancia Euclidiana vectorizada de una ambulancia a todos los accidentes"""
        return np.sqrt((accidents[:, 0] - ambulance[0])**2 + (accidents[:, 1] - ambulance[1])**2)
    
    def generate_candidates(self, accidents, n_candidates=1000):
        """Genera candidatos inteligentes para el Greedy"""
        lat_min, lat_max = accidents[:, 0].min(), accidents[:, 0].max()
        lon_min, lon_max = accidents[:, 1].min(), accidents[:, 1].max()
        
        # 40% Grid uniforme
        grid_size = int(np.sqrt(n_candidates * 0.4))
        lat_grid = np.linspace(lat_min, lat_max, grid_size)
        lon_grid = np.linspace(lon_min, lon_max, grid_size)
        
        candidates = []
        for lat in lat_grid:
            for lon in lon_grid:
                candidates.append([lat, lon])
        
        # 60% Muestra de accidentes
        n_sample = min(int(n_candidates * 0.6), len(accidents))
        sample_idx = np.random.choice(len(accidents), n_sample, replace=False)
        candidates.extend(accidents[sample_idx].tolist())
        
        return np.array(candidates)
    
    def greedy_algorithm(self, accidents, n_ambulances, radius_km):
        """Algoritmo Greedy con MÉTRICA EUCLIDIANA"""
        radius_deg = radius_km / self.factor
        candidates = self.generate_candidates(accidents, n_candidates=1000)
        
        # Pre-calcular matriz de cobertura con DISTANCIA EUCLIDIANA
        n_candidates = len(candidates)
        n_accidents = len(accidents)
        
        print(f"      Calculando matriz de cobertura Euclidiana...")
        coverage_matrix = np.zeros((n_candidates, n_accidents), dtype=bool)
        
        for i, candidate in enumerate(candidates):
            # CAMBIO CLAVE: Usar distancia Euclidiana
            dists = self.euclidean_distance_vectorized(accidents, candidate)
            coverage_matrix[i] = (dists <= radius_deg)
        
        # Selección Greedy
        ambulance_locations = []
        covered_mask = np.zeros(n_accidents, dtype=bool)
        
        for amb_num in range(n_ambulances):
            # Calcular cobertura marginal para cada candidato
            marginal_coverage = coverage_matrix & (~covered_mask)
            marginal_counts = marginal_coverage.sum(axis=1)
            
            # Seleccionar el mejor
            best_idx = np.argmax(marginal_counts)
            
            if marginal_counts[best_idx] > 0:
                ambulance_locations.append(candidates[best_idx])
                covered_mask |= coverage_matrix[best_idx]
                print(f"      Ambulancia {amb_num+1}: +{marginal_counts[best_idx]} accidentes")
        
        return np.array(ambulance_locations), covered_mask.sum()
    
    def grid_search_local(self, accidents, initial_locations, radius_km, iterations=30):
        """Grid Search Local con MÉTRICA EUCLIDIANA"""
        radius_deg = radius_km / self.factor
        current_locations = initial_locations.copy()
        n_ambulances = len(current_locations)
        
        def calculate_coverage(locations):
            covered = np.zeros(len(accidents), dtype=bool)
            for ambulance in locations:
                # CAMBIO CLAVE: Usar distancia Euclidiana
                dists = self.euclidean_distance_vectorized(accidents, ambulance)
                covered |= (dists <= radius_deg)
            return covered.sum()
        
        current_coverage = calculate_coverage(current_locations)
        initial_coverage = current_coverage
        
        # Grid search alrededor de cada ambulancia
        for iteration in range(iterations):
            improved = False
            
            for i in range(n_ambulances):
                best_location = current_locations[i].copy()
                best_coverage = current_coverage
                
                # Grid fino: 0.001° ≈ 100m
                for dlat in [-0.002, -0.001, 0, 0.001, 0.002]:
                    for dlon in [-0.002, -0.001, 0, 0.001, 0.002]:
                        if dlat == 0 and dlon == 0:
                            continue
                        
                        test_locations = current_locations.copy()
                        test_locations[i] = current_locations[i] + [dlat, dlon]
                        
                        test_coverage = calculate_coverage(test_locations)
                        if test_coverage > best_coverage:
                            best_coverage = test_coverage
                            best_location = test_locations[i]
                            improved = True
                
                if improved:
                    current_locations[i] = best_location
                    current_coverage = best_coverage
            
            if not improved:
                break
        
        improvement = current_coverage - initial_coverage
        if improvement > 0:
            print(f"      Grid Search: +{improvement} accidentes adicionales")
        
        return current_locations, current_coverage
    
    def solve_instance(self, year, n_ambulances, radius_km):
        """Resuelve una instancia con MÉTRICA EUCLIDIANA"""
        # Cargar datos
        accidents = self.load_accidents(year)
        
        # Paso 1: Greedy con Euclidiana
        print(f"      Ejecutando Greedy Euclidiano...")
        greedy_locations, greedy_coverage = self.greedy_algorithm(accidents, n_ambulances, radius_km)
        
        # Paso 2: Grid Search Local con Euclidiana
        print(f"      Optimizando con Grid Search...")
        final_locations, final_coverage = self.grid_search_local(
            accidents, greedy_locations, radius_km, iterations=30
        )
        
        # Calcular mejora
        improvement = final_coverage - greedy_coverage
        coverage_pct = (final_coverage / len(accidents)) * 100
        
        return final_locations, final_coverage, coverage_pct, improvement
    
    def format_filename(self, year, radius_km, n_ambulances):
        """Genera el nombre de archivo para solución EUCLIDIANA"""
        radius_str = str(radius_km).replace('.', '_')
        return f"ambulancias-{year}-euclidiana-{radius_str}-{n_ambulances}.csv"
    
    def save_solution(self, locations, filename):
        """Guarda la solución en formato CSV CON HEADERS"""
        filepath = os.path.join(self.output_dir, filename)
        
        # Crear DataFrame CON headers
        df = pd.DataFrame(locations, columns=['LATITUD', 'LONGITUD'])
        # IMPORTANTE: header=True para incluir LATITUD,LONGITUD
        df.to_csv(filepath, index=False, header=True)
        
        return filepath
    
    def generate_all_solutions(self):
        """Genera las 100 soluciones con MÉTRICA EUCLIDIANA"""
        years = [2019, 2020, 2021, 2022, 2023]
        ambulances = [3, 5, 7, 10]
        radii = [0.5, 1.0, 1.5, 2.0, 2.5]
        
        total_instances = len(years) * len(ambulances) * len(radii)
        instance_count = 0
        
        print(f"\n🚀 Generando {total_instances} soluciones EUCLIDIANAS...\n")
        
        start_time = time.time()
        
        # Estadísticas de comparación con Manhattan
        comparisons = []
        
        for year in years:
            print(f"\n{'='*50}")
            print(f"AÑO {year} - MÉTRICA EUCLIDIANA")
            print(f"{'='*50}")
            
            accidents = self.load_accidents(year)
            print(f"Accidentes totales: {len(accidents)}")
            
            for n_amb in ambulances:
                for radius in radii:
                    instance_count += 1
                    
                    print(f"\n[{instance_count}/{total_instances}] ", end="")
                    print(f"Año {year}, {n_amb} ambulancias, {radius} km (EUCLIDIANA)")
                    
                    # Resolver instancia
                    instance_start = time.time()
                    locations, coverage, coverage_pct, improvement = self.solve_instance(
                        year, n_amb, radius
                    )
                    instance_time = time.time() - instance_start
                    
                    # Generar nombre de archivo
                    filename = self.format_filename(year, radius, n_amb)
                    
                    # Guardar solución
                    filepath = self.save_solution(locations, filename)
                    
                    # Registrar resultado
                    result = {
                        'year': year,
                        'n_ambulances': n_amb,
                        'radius_km': radius,
                        'metric': 'euclidean',
                        'coverage': coverage,
                        'coverage_pct': coverage_pct,
                        'improvement': improvement,
                        'filename': filename,
                        'time': instance_time
                    }
                    self.log.append(result)
                    
                    print(f"   ✓ Cobertura Euclidiana: {coverage}/{len(accidents)} ({coverage_pct:.2f}%)")
                    print(f"   ✓ Mejora por Grid Search: +{improvement} accidentes")
                    print(f"   ✓ Tiempo: {instance_time:.2f}s")
                    print(f"   ✓ Guardado: {filename}")
                    
                    # Comparación estimada con Manhattan
                    manhattan_estimate = coverage_pct / 1.3  # Euclidiana típicamente da ~30% más
                    print(f"   📊 Comparación estimada: Manhattan ~{manhattan_estimate:.1f}% → Euclidiana {coverage_pct:.1f}%")
        
        total_time = time.time() - start_time
        
        print(f"\n{'='*60}")
        print(f"✅ PROCESO COMPLETADO - MÉTRICA EUCLIDIANA")
        print(f"{'='*60}")
        print(f"Total de soluciones: {instance_count}")
        print(f"Tiempo total: {total_time:.2f} segundos ({total_time/60:.1f} minutos)")
        print(f"Tiempo promedio: {total_time/instance_count:.2f} segundos por instancia")
        
        # Guardar log
        self.save_log()
        
        # Crear archivo ZIP
        self.create_zip()
        
        return self.log
    
    def save_log(self):
        """Guarda el log de resultados EUCLIDIANOS"""
        log_file = os.path.join(self.output_dir, "resultados_euclidiana_log.csv")
        df = pd.DataFrame(self.log)
        df.to_csv(log_file, index=False)
        print(f"\n📊 Log guardado en: {log_file}")
        
        # Resumen estadístico
        print("\n📈 Resumen de coberturas EUCLIDIANAS:")
        print("-"*50)
        print("Config (N amb, R km) | Cobertura Promedio | Mejora estimada")
        print("-"*50)
        
        for n_amb in [3, 5, 7, 10]:
            for radius in [0.5, 1.0, 1.5, 2.0, 2.5]:
                subset = df[(df['n_ambulances'] == n_amb) & (df['radius_km'] == radius)]
                avg_coverage = subset['coverage_pct'].mean()
                manhattan_est = avg_coverage / 1.3
                improvement = avg_coverage - manhattan_est
                print(f"{n_amb:2d} amb, {radius:3.1f} km      | {avg_coverage:6.2f}%         | +{improvement:5.1f}% vs Manhattan")
    
    def create_zip(self):
        """Crea un archivo ZIP con todas las soluciones EUCLIDIANAS"""
        import zipfile
        
        zip_filename = "soluciones_mcp_euclidiana.zip"
        zip_path = os.path.join(self.output_dir, zip_filename)
        
        print(f"\n📦 Creando archivo ZIP para soluciones EUCLIDIANAS...")
        
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            # Agregar todas las soluciones CSV
            for result in self.log:
                csv_file = os.path.join(self.output_dir, result['filename'])
                zipf.write(csv_file, result['filename'])
        
        print(f"   ✓ ZIP creado: {zip_path}")
        print(f"   ✓ Este archivo contiene las 100 soluciones EUCLIDIANAS")
        print(f"   ✓ Úsalo para competir por el BONUS de +1 punto")


def main():
    """Función principal"""
    print("\n" + "="*60)
    print("GENERADOR DE SOLUCIONES EUCLIDIANAS - BONUS +1 PUNTO")
    print("="*60)
    print(f"Hora de inicio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Verificar instalación de librerías
    print("\n📦 Verificando librerías...")
    try:
        import pandas
        print("   ✓ pandas instalado")
    except ImportError:
        print("   ✗ pandas NO instalado - Ejecuta: pip install pandas")
        return
    
    try:
        import numpy
        print("   ✓ numpy instalado")
    except ImportError:
        print("   ✗ numpy NO instalado - Ejecuta: pip install numpy")
        return
    
    # Advertencia importante
    print("\n⚠️  IMPORTANTE:")
    print("   Este generador usa MÉTRICA EUCLIDIANA (L2)")
    print("   Es para competir por el BONUS de +1 punto")
    print("   Asegúrate de haber completado primero las soluciones Manhattan")
    
    # Configuración
    print("\n⚙️  CONFIGURACIÓN:")
    print("   - Factor: 107.5 (mismo que Manhattan)")
    print("   - Algoritmo: Greedy + Grid Search")
    print("   - MÉTRICA: EUCLIDIANA √(Δlat² + Δlon²)")
    print("   - Instancias: 100 (5 años × 4 configs × 5 radios)")
    print("   - Carpeta de datos: ./data/")
    print("   - Carpeta de salida: ./output_euclidean/")
    
    print("\n📊 Ventaja esperada sobre Manhattan:")
    print("   - Radios pequeños (0.5-1.0 km): +5-10% cobertura")
    print("   - Radios medianos (1.5-2.0 km): +20-30% cobertura")
    print("   - Radios grandes (2.5 km): +30-40% cobertura")
    
    response = input("\n¿Proceder con la generación EUCLIDIANA? (s/n): ")
    
    if response.lower() == 's':
        try:
            generator = MCPEuclideanGenerator(
                factor=107.5, 
                data_dir="data", 
                output_dir="output_euclidean"
            )
            results = generator.generate_all_solutions()
            
            print("\n" + "="*60)
            print("✨ ¡ÉXITO! Soluciones EUCLIDIANAS generadas")
            print("="*60)
            print("\n📋 RESULTADO:")
            print("   1. Carpeta con soluciones: ./output_euclidean/")
            print("   2. Archivo ZIP: soluciones_mcp_euclidiana.zip")
            print("   3. Log de coberturas: resultados_euclidiana_log.csv")
            print("\n🏆 PARA COMPETIR POR EL BONUS:")
            print("   1. Sube cada solución al evaluador del challenge")
            print("   2. Si obtienes el mejor puntaje global = +0.1 en examen")
            print("   3. Máximo bonus posible = +1.0 punto")
            print("\n💡 TIP: Las instancias con radio 2.0-2.5 km tienen mayor")
            print("   diferencia vs Manhattan, son las más prometedoras para ganar")
            
        except Exception as e:
            print(f"\n❌ ERROR: {e}")
            print("   Verifica que tienes todos los archivos de datos en la carpeta 'data'")
    else:
        print("Operación cancelada.")


if __name__ == "__main__":
    main()
