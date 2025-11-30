#!/usr/bin/env python3
"""
GENERADOR FINAL DE SOLUCIONES MCP - VERSIÓN LOCAL (CORREGIDA)
Competencia de Optimización - ITAM
Factor validado: 107.5
Algoritmo: Greedy + Grid Search Local
FORMATO: Incluye headers LATITUD,LONGITUD
"""

import pandas as pd
import numpy as np
import os
import time
from datetime import datetime

class MCPSolutionGenerator:
    def __init__(self, factor=107.5, data_dir="data", output_dir="output"):
        self.factor = factor
        self.data_dir = data_dir
        self.output_dir = output_dir
        
        # Crear directorio de salida si no existe
        os.makedirs(output_dir, exist_ok=True)
        
        # Log de resultados
        self.log = []
        
        print("="*60)
        print("GENERADOR DE SOLUCIONES MCP - VERSIÓN FINAL")
        print("="*60)
        print(f"Factor de conversión: {self.factor}")
        print(f"Directorio de datos: {self.data_dir}")
        print(f"Directorio de salida: {self.output_dir}")
        print(f"Algoritmo: Greedy + Grid Search Local")
        print(f"FORMATO: Con headers LATITUD,LONGITUD")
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
        # Mapeo de archivos disponibles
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
    
    def generate_candidates(self, accidents, n_candidates=800):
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
        """Algoritmo Greedy optimizado"""
        radius_deg = radius_km / self.factor
        candidates = self.generate_candidates(accidents)
        
        # Pre-calcular matriz de cobertura
        n_candidates = len(candidates)
        n_accidents = len(accidents)
        
        # Para optimizar memoria y tiempo, procesamos por bloques
        coverage_matrix = np.zeros((n_candidates, n_accidents), dtype=bool)
        
        for i, candidate in enumerate(candidates):
            dists = np.abs(accidents[:, 0] - candidate[0]) + np.abs(accidents[:, 1] - candidate[1])
            coverage_matrix[i] = (dists <= radius_deg)
        
        # Selección Greedy
        ambulance_locations = []
        covered_mask = np.zeros(n_accidents, dtype=bool)
        
        for _ in range(n_ambulances):
            # Calcular cobertura marginal para cada candidato
            marginal_coverage = coverage_matrix & (~covered_mask)
            marginal_counts = marginal_coverage.sum(axis=1)
            
            # Seleccionar el mejor
            best_idx = np.argmax(marginal_counts)
            
            if marginal_counts[best_idx] > 0:
                ambulance_locations.append(candidates[best_idx])
                covered_mask |= coverage_matrix[best_idx]
        
        return np.array(ambulance_locations), covered_mask.sum()
    
    def grid_search_local(self, accidents, initial_locations, radius_km, iterations=30):
        """Grid Search Local para refinamiento"""
        radius_deg = radius_km / self.factor
        current_locations = initial_locations.copy()
        n_ambulances = len(current_locations)
        
        def calculate_coverage(locations):
            covered = np.zeros(len(accidents), dtype=bool)
            for ambulance in locations:
                dists = np.abs(accidents[:, 0] - ambulance[0]) + np.abs(accidents[:, 1] - ambulance[1])
                covered |= (dists <= radius_deg)
            return covered.sum()
        
        current_coverage = calculate_coverage(current_locations)
        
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
        
        return current_locations, current_coverage
    
    def solve_instance(self, year, n_ambulances, radius_km):
        """Resuelve una instancia específica"""
        # Cargar datos
        accidents = self.load_accidents(year)
        
        # Paso 1: Greedy
        greedy_locations, greedy_coverage = self.greedy_algorithm(accidents, n_ambulances, radius_km)
        
        # Paso 2: Grid Search Local
        final_locations, final_coverage = self.grid_search_local(
            accidents, greedy_locations, radius_km, iterations=30
        )
        
        # Calcular mejora
        improvement = final_coverage - greedy_coverage
        coverage_pct = (final_coverage / len(accidents)) * 100
        
        return final_locations, final_coverage, coverage_pct, improvement
    
    def format_filename(self, year, radius_km, n_ambulances):
        """Genera el nombre de archivo correcto"""
        # Convertir radio a string con guión bajo
        radius_str = str(radius_km).replace('.', '_')
        return f"ambulancias-{year}-manhattan-{radius_str}-{n_ambulances}.csv"
    
    def save_solution(self, locations, filename):
        """Guarda la solución en formato CSV CON HEADERS"""
        filepath = os.path.join(self.output_dir, filename)
        
        # Crear DataFrame CON headers
        df = pd.DataFrame(locations, columns=['LATITUD', 'LONGITUD'])
        # IMPORTANTE: header=True para incluir LATITUD,LONGITUD
        df.to_csv(filepath, index=False, header=True)
        
        return filepath
    
    def generate_all_solutions(self):
        """Genera las 100 soluciones obligatorias"""
        # Configuración de todas las instancias
        years = [2019, 2020, 2021, 2022, 2023]
        ambulances = [3, 5, 7, 10]
        radii = [0.5, 1.0, 1.5, 2.0, 2.5]
        
        total_instances = len(years) * len(ambulances) * len(radii)
        instance_count = 0
        
        print(f"\n🚀 Generando {total_instances} soluciones...\n")
        
        start_time = time.time()
        
        for year in years:
            print(f"\n{'='*50}")
            print(f"AÑO {year}")
            print(f"{'='*50}")
            
            accidents = self.load_accidents(year)
            print(f"Accidentes totales: {len(accidents)}")
            
            for n_amb in ambulances:
                for radius in radii:
                    instance_count += 1
                    
                    print(f"\n[{instance_count}/{total_instances}] ", end="")
                    print(f"Año {year}, {n_amb} ambulancias, {radius} km")
                    
                    # Resolver instancia
                    instance_start = time.time()
                    locations, coverage, coverage_pct, improvement = self.solve_instance(
                        year, n_amb, radius
                    )
                    instance_time = time.time() - instance_start
                    
                    # Generar nombre de archivo
                    filename = self.format_filename(year, radius, n_amb)
                    
                    # Guardar solución CON HEADERS
                    filepath = self.save_solution(locations, filename)
                    
                    # Registrar resultado
                    result = {
                        'year': year,
                        'n_ambulances': n_amb,
                        'radius_km': radius,
                        'coverage': coverage,
                        'coverage_pct': coverage_pct,
                        'improvement': improvement,
                        'filename': filename,
                        'time': instance_time
                    }
                    self.log.append(result)
                    
                    print(f"   ✓ Cobertura: {coverage}/{len(accidents)} ({coverage_pct:.2f}%)")
                    print(f"   ✓ Mejora por Grid Search: +{improvement} accidentes")
                    print(f"   ✓ Tiempo: {instance_time:.2f}s")
                    print(f"   ✓ Guardado: {filename} (con headers)")
        
        total_time = time.time() - start_time
        
        print(f"\n{'='*60}")
        print(f"✅ PROCESO COMPLETADO")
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
        """Guarda el log de resultados"""
        log_file = os.path.join(self.output_dir, "resultados_log.csv")
        df = pd.DataFrame(self.log)
        df.to_csv(log_file, index=False)
        print(f"\n📊 Log guardado en: {log_file}")
        
        # Resumen estadístico
        print("\n📈 Resumen de coberturas promedio:")
        print("-"*40)
        for n_amb in [3, 5, 7, 10]:
            for radius in [0.5, 1.0, 1.5, 2.0, 2.5]:
                subset = df[(df['n_ambulances'] == n_amb) & (df['radius_km'] == radius)]
                avg_coverage = subset['coverage_pct'].mean()
                print(f"{n_amb} amb, {radius} km: {avg_coverage:.1f}%")
    
    def create_zip(self):
        """Crea un archivo ZIP con todas las soluciones"""
        import zipfile
        
        zip_filename = "soluciones_mcp.zip"
        zip_path = os.path.join(self.output_dir, zip_filename)
        
        print(f"\n📦 Creando archivo ZIP...")
        
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            # Agregar todas las soluciones CSV
            for result in self.log:
                csv_file = os.path.join(self.output_dir, result['filename'])
                zipf.write(csv_file, result['filename'])
        
        print(f"   ✓ ZIP creado: {zip_path}")
        print(f"   ✓ Este es el archivo que debes subir a Canvas")


def main():
    """Función principal"""
    print("\n" + "="*60)
    print("INICIANDO GENERACIÓN DE 100 SOLUCIONES MCP")
    print("FORMATO CORREGIDO: Con headers LATITUD,LONGITUD")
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
    
    # Configuración
    print("\n⚙️  CONFIGURACIÓN:")
    print("   - Factor: 107.5")
    print("   - Algoritmo: Greedy + Grid Search")
    print("   - Instancias: 100 (5 años × 4 configs × 5 radios)")
    print("   - Formato: CSV con headers LATITUD,LONGITUD")
    print("   - Carpeta de datos: ./data/")
    print("   - Carpeta de salida: ./output/")
    
    response = input("\n¿Proceder con la generación? (s/n): ")
    
    if response.lower() == 's':
        try:
            generator = MCPSolutionGenerator(factor=107.5, data_dir="data", output_dir="output")
            results = generator.generate_all_solutions()
            
            print("\n" + "="*60)
            print("✨ ¡ÉXITO! Todas las soluciones han sido generadas")
            print("="*60)
            print("\n📋 SIGUIENTE PASO:")
            print("   1. Ve a la carpeta 'output'")
            print("   2. Verifica que los CSV tienen headers LATITUD,LONGITUD")
            print("   3. Encuentra el archivo 'soluciones_mcp.zip'")
            print("   4. Sube ese ZIP a Canvas")
            print("\n💡 TIP: Puedes verificar las coberturas en 'resultados_log.csv'")
            
        except Exception as e:
            print(f"\n❌ ERROR: {e}")
            print("   Verifica que tienes todos los archivos de datos en la carpeta 'data'")
    else:
        print("Operación cancelada.")


if __name__ == "__main__":
    main()
