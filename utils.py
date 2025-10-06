"""
Utilidades para interpolación, métricas y exportación
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.interpolate import interp1d, UnivariateSpline, BSpline, splrep, splev
from scipy.signal import savgol_filter
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import io
import base64
from typing import Dict, Any, Optional, Tuple, List

def apply_interpolation(df: pd.DataFrame, method: str, num_points: int = 300, **kwargs) -> pd.DataFrame:
    """
    Aplicar método de interpolación específico
    
    Args:
        df: DataFrame con columnas X, Y
        method: Método de interpolación ('linear', 'quadratic', 'cubic', 'spline', 'polynomial', 'savgol')
        num_points: Número de puntos para la interpolación
        **kwargs: Parámetros específicos del método
    """
    if len(df) < 2:
        return df.copy()
    
    # Ordenar por X y eliminar duplicados
    df_sorted = df.sort_values(df.columns[0]).drop_duplicates(subset=[df.columns[0]]).reset_index(drop=True)
    x = df_sorted.iloc[:, 0].values
    y = df_sorted.iloc[:, 1].values
    
    # Crear nueva grilla X
    x_new = np.linspace(x.min(), x.max(), num_points)
    
    try:
        if method == 'linear':
            f = interp1d(x, y, kind='linear', fill_value='extrapolate')
            y_new = f(x_new)
            
        elif method == 'quadratic':
            if len(x) < 3:
                # Fallback a linear si no hay suficientes puntos
                f = interp1d(x, y, kind='linear', fill_value='extrapolate')
            else:
                f = interp1d(x, y, kind='quadratic', fill_value='extrapolate')
            y_new = f(x_new)
            
        elif method == 'cubic':
            if len(x) < 4:
                # Fallback a quadratic/linear
                kind = 'quadratic' if len(x) >= 3 else 'linear'
                f = interp1d(x, y, kind=kind, fill_value='extrapolate')
            else:
                f = interp1d(x, y, kind='cubic', fill_value='extrapolate')
            y_new = f(x_new)
            
        elif method == 'spline':
            smoothing_factor = kwargs.get('smoothing_factor', 1.0)
            if len(x) < 4:
                # Fallback para pocos puntos
                f = interp1d(x, y, kind='linear', fill_value='extrapolate')
                y_new = f(x_new)
            else:
                spline = UnivariateSpline(x, y, s=smoothing_factor * len(x))
                y_new = spline(x_new)
                
        elif method == 'polynomial':
            poly_degree = kwargs.get('poly_degree', 3)
            poly_degree = min(poly_degree, len(x) - 1)  # No puede ser mayor que n-1 puntos
            if poly_degree < 1:
                poly_degree = 1
            
            # Ajustar polinomio
            coeffs = np.polyfit(x, y, poly_degree)
            poly = np.poly1d(coeffs)
            y_new = poly(x_new)
            
        elif method == 'savgol':
            window_length = kwargs.get('window_length', 21)
            poly_order = kwargs.get('poly_order', 2)
            
            # Ajustar window_length si es necesario
            window_length = min(window_length, len(y))
            if window_length % 2 == 0:
                window_length -= 1
            if window_length < 5:
                window_length = 5 if len(y) >= 5 else len(y)
            
            poly_order = min(poly_order, window_length - 1)
            
            # Primero interpolar a la nueva grilla, luego aplicar filtro
            f = interp1d(x, y, kind='linear', fill_value='extrapolate')
            y_interp = f(x_new)
            
            # Aplicar filtro Savitzky-Golay
            if len(y_interp) >= window_length:
                y_new = savgol_filter(y_interp, window_length, poly_order)
            else:
                y_new = y_interp
                
        else:
            raise ValueError(f"Método de interpolación '{method}' no soportado")
        
        # Crear DataFrame resultado
        result_df = pd.DataFrame({
            df.columns[0]: x_new,
            df.columns[1]: y_new
        })
        
        return result_df
        
    except Exception as e:
        print(f"Error en interpolación {method}: {e}")
        # Fallback a interpolación lineal
        f = interp1d(x, y, kind='linear', fill_value='extrapolate')
        y_new = f(x_new)
        return pd.DataFrame({
            df.columns[0]: x_new,
            df.columns[1]: y_new
        })

def calculate_metrics(original_df: pd.DataFrame, interpolated_df: pd.DataFrame) -> Dict[str, float]:
    """
    Calcular métricas de calidad de interpolación
    """
    if len(original_df) == 0 or len(interpolated_df) == 0:
        return {}
    
    try:
        # Interpolar datos interpolados en los puntos originales para comparación
        x_orig = original_df.iloc[:, 0].values
        y_orig = original_df.iloc[:, 1].values
        
        x_interp = interpolated_df.iloc[:, 0].values
        y_interp = interpolated_df.iloc[:, 1].values
        
        # Crear función de interpolación a partir de datos interpolados
        f_interp = interp1d(x_interp, y_interp, kind='linear', 
                           bounds_error=False, fill_value='extrapolate')
        
        # Evaluar en puntos originales
        y_predicted = f_interp(x_orig)
        
        # Filtrar valores válidos (no NaN, no infinitos)
        valid_mask = np.isfinite(y_orig) & np.isfinite(y_predicted)
        y_orig_valid = y_orig[valid_mask]
        y_pred_valid = y_predicted[valid_mask]
        
        if len(y_orig_valid) == 0:
            return {'error': 'No valid data points for comparison'}
        
        # Calcular métricas
        r2 = r2_score(y_orig_valid, y_pred_valid)
        rmse = np.sqrt(mean_squared_error(y_orig_valid, y_pred_valid))
        mae = mean_absolute_error(y_orig_valid, y_pred_valid)
        
        # Métricas adicionales
        mape = np.mean(np.abs((y_orig_valid - y_pred_valid) / np.clip(np.abs(y_orig_valid), 1e-10, None))) * 100
        max_error = np.max(np.abs(y_orig_valid - y_pred_valid))
        
        return {
            'r_squared': float(r2),
            'rmse': float(rmse),
            'mae': float(mae),
            'mape': float(mape),
            'max_error': float(max_error)
        }
        
    except Exception as e:
        print(f"Error calculando métricas: {e}")
        return {'error': str(e)}

def generate_comparison_plot(original_df: pd.DataFrame, 
                           interpolated_results: Dict[str, pd.DataFrame],
                           title: str = "Comparación de Métodos de Interpolación") -> go.Figure:
    """
    Generar gráfico de comparación entre métodos
    """
    fig = go.Figure()
    
    # Datos originales
    fig.add_trace(go.Scatter(
        x=original_df.iloc[:, 0],
        y=original_df.iloc[:, 1],
        mode='markers',
        name='Datos Originales',
        marker=dict(size=8, color='black', symbol='circle')
    ))
    
    # Colores para cada método
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    method_names = {
        'linear': 'Lineal',
        'quadratic': 'Cuadrática',
        'cubic': 'Cúbica',
        'spline': 'Spline',
        'polynomial': 'Polinomial',
        'savgol': 'Savitzky-Golay'
    }
    
    for i, (method, df_interp) in enumerate(interpolated_results.items()):
        color = colors[i % len(colors)]
        name = method_names.get(method, method.capitalize())
        
        fig.add_trace(go.Scatter(
            x=df_interp.iloc[:, 0],
            y=df_interp.iloc[:, 1],
            mode='lines',
            name=name,
            line=dict(color=color, width=2),
            opacity=0.8
        ))
    
    fig.update_layout(
        title=title,
        xaxis_title=original_df.columns[0] if len(original_df.columns) > 0 else 'X',
        yaxis_title=original_df.columns[1] if len(original_df.columns) > 1 else 'Y',
        template="plotly_white",
        hovermode='x unified',
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        )
    )
    
    return fig

def create_residuals_analysis(original_df: pd.DataFrame, 
                            interpolated_df: pd.DataFrame) -> go.Figure:
    """
    Crear análisis de residuos
    """
    try:
        # Calcular residuos
        x_orig = original_df.iloc[:, 0].values
        y_orig = original_df.iloc[:, 1].values
        
        x_interp = interpolated_df.iloc[:, 0].values
        y_interp = interpolated_df.iloc[:, 1].values
        
        # Interpolar para obtener residuos
        f_interp = interp1d(x_interp, y_interp, kind='linear', 
                           bounds_error=False, fill_value='extrapolate')
        y_predicted = f_interp(x_orig)
        
        residuals = y_orig - y_predicted
        
        # Crear subplot
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Residuos vs X', 'Residuos vs Y predicho', 
                          'Histograma de Residuos', 'Q-Q Plot (aprox)'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Residuos vs X
        fig.add_trace(
            go.Scatter(x=x_orig, y=residuals, mode='markers', name='Residuos vs X'),
            row=1, col=1
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=1)
        
        # Residuos vs Y predicho
        fig.add_trace(
            go.Scatter(x=y_predicted, y=residuals, mode='markers', name='Residuos vs Y pred'),
            row=1, col=2
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=2)
        
        # Histograma de residuos
        fig.add_trace(
            go.Histogram(x=residuals, name='Dist. Residuos', nbinsx=20),
            row=2, col=1
        )
        
        # Q-Q plot aproximado (residuos ordenados vs cuantiles teóricos)
        sorted_residuals = np.sort(residuals)
        theoretical_quantiles = np.linspace(-2, 2, len(sorted_residuals))
        fig.add_trace(
            go.Scatter(x=theoretical_quantiles, y=sorted_residuals, 
                      mode='markers', name='Q-Q Plot'),
            row=2, col=2
        )
        # Línea de referencia para normalidad
        fig.add_trace(
            go.Scatter(x=[-2, 2], y=[-2*np.std(residuals), 2*np.std(residuals)],
                      mode='lines', line=dict(dash='dash', color='red'),
                      name='Referencia Normal'),
            row=2, col=2
        )
        
        fig.update_layout(
            title="Análisis de Residuos",
            template="plotly_white",
            showlegend=False,
            height=600
        )
        
        return fig
        
    except Exception as e:
        # Figura vacía con error
        fig = go.Figure()
        fig.add_annotation(
            text=f"Error en análisis de residuos: {str(e)}",
            x=0.5, y=0.5,
            xref="paper", yref="paper",
            showarrow=False
        )
        return fig

def export_data_to_csv(data_dict: Dict[str, pd.DataFrame], filename: str = None) -> str:
    """
    Exportar datos a CSV
    """
    if not filename:
        import time
        filename = f"datos_exportados_{int(time.time())}.csv"
    
    if len(data_dict) == 1:
        # Un solo dataset
        df = list(data_dict.values())[0]
        csv_string = df.to_csv(index=False)
    else:
        # Múltiples datasets - combinar con identificadores
        combined_rows = []
        for name, df in data_dict.items():
            df_copy = df.copy()
            df_copy['Dataset'] = name
            combined_rows.append(df_copy)
        
        combined_df = pd.concat(combined_rows, ignore_index=True)
        csv_string = combined_df.to_csv(index=False)
    
    return csv_string

def export_data_to_excel(data_dict: Dict[str, pd.DataFrame]) -> bytes:
    """
    Exportar datos a Excel con múltiples hojas
    """
    buffer = io.BytesIO()
    
    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
        for name, df in data_dict.items():
            # Limpiar nombre de hoja (Excel tiene restricciones)
            sheet_name = name.replace('/', '_').replace('\\', '_')[:31]
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    
    buffer.seek(0)
    return buffer.getvalue()

def create_advanced_comparison_metrics(original_df: pd.DataFrame,
                                     interpolation_results: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Crear tabla completa de métricas comparativas
    """
    metrics_data = []
    
    method_names = {
        'linear': 'Lineal',
        'quadratic': 'Cuadrática',
        'cubic': 'Cúbica',
        'spline': 'Spline Suavizado',
        'polynomial': 'Polinomial',
        'savgol': 'Savitzky-Golay'
    }
    
    for method, df_interp in interpolation_results.items():
        metrics = calculate_metrics(original_df, df_interp)
        
        if 'error' not in metrics:
            row = {
                'Método': method_names.get(method, method.capitalize()),
                'R² Score': f"{metrics.get('r_squared', 0):.4f}",
                'RMSE': f"{metrics.get('rmse', 0):.4f}",
                'MAE': f"{metrics.get('mae', 0):.4f}",
                'MAPE (%)': f"{metrics.get('mape', 0):.2f}",
                'Error Máximo': f"{metrics.get('max_error', 0):.4f}",
                'Puntos Generados': len(df_interp),
                'Factor Resolución': f"{len(df_interp) / len(original_df):.1f}x"
            }
        else:
            row = {
                'Método': method_names.get(method, method.capitalize()),
                'R² Score': 'Error',
                'RMSE': 'Error', 
                'MAE': 'Error',
                'MAPE (%)': 'Error',
                'Error Máximo': 'Error',
                'Puntos Generados': len(df_interp),
                'Factor Resolución': 'N/A'
            }
        
        metrics_data.append(row)
    
    return pd.DataFrame(metrics_data)

def smooth_data_adaptive(df: pd.DataFrame, method: str = 'savgol', **kwargs) -> pd.DataFrame:
    """
    Aplicar suavizado adaptativo a los datos
    """
    if len(df) < 5:
        return df.copy()
    
    x = df.iloc[:, 0].values
    y = df.iloc[:, 1].values
    
    if method == 'savgol':
        window_length = kwargs.get('window_length', min(21, len(y)//3))
        if window_length % 2 == 0:
            window_length += 1
        if window_length > len(y):
            window_length = len(y) if len(y) % 2 == 1 else len(y) - 1
        
        poly_order = kwargs.get('poly_order', min(3, window_length - 1))
        
        y_smooth = savgol_filter(y, window_length, poly_order)
        
    elif method == 'rolling_mean':
        window = kwargs.get('window', 5)
        df_temp = pd.DataFrame({'x': x, 'y': y})
        y_smooth = df_temp['y'].rolling(window=window, center=True, min_periods=1).mean().values
        
    elif method == 'exponential':
        alpha = kwargs.get('alpha', 0.3)
        y_smooth = pd.Series(y).ewm(alpha=alpha).mean().values
        
    else:
        return df.copy()
    
    return pd.DataFrame({
        df.columns[0]: x,
        df.columns[1]: y_smooth
    })

def detect_outliers(df: pd.DataFrame, method: str = 'iqr', threshold: float = 1.5) -> np.ndarray:
    """
    Detectar outliers en los datos
    """
    if len(df) < 4:
        return np.zeros(len(df), dtype=bool)
    
    y = df.iloc[:, 1].values
    
    if method == 'iqr':
        Q1 = np.percentile(y, 25)
        Q3 = np.percentile(y, 75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        
        outliers = (y < lower_bound) | (y > upper_bound)
        
    elif method == 'zscore':
        z_scores = np.abs((y - np.mean(y)) / np.std(y))
        outliers = z_scores > threshold
        
    elif method == 'modified_zscore':
        median_y = np.median(y)
        mad = np.median(np.abs(y - median_y))
        modified_z_scores = 0.6745 * (y - median_y) / mad
        outliers = np.abs(modified_z_scores) > threshold
        
    else:
        outliers = np.zeros(len(y), dtype=bool)
    
    return outliers
