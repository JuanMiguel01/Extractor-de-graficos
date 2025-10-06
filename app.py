import streamlit as st
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import io
import base64

# Inicializar estado de la sesión
if 'current_df' not in st.session_state:
    st.session_state.current_df = None
if 'interpolation_results' not in st.session_state:
    st.session_state.interpolation_results = {}

# Configuración de la página
st.set_page_config(
    page_title="📈 Editor Avanzado de Curvas",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizado
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(90deg, #1f77b4, #17a2b8);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .metric-container {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #1f77b4;
    }
    .st-emotion-cache-1y4p8pa {
        max-width: 100%;
    }
</style>
""", unsafe_allow_html=True)

def apply_interpolation(df: pd.DataFrame, method: str, num_points: int = 300, **kwargs) -> pd.DataFrame:
    """Aplicar método de interpolación específico"""
    if len(df) < 2:
        return df.copy()
    
    df_sorted = df.sort_values(df.columns[0]).drop_duplicates(subset=[df.columns[0]]).reset_index(drop=True)
    x = df_sorted.iloc[:, 0].values
    y = df_sorted.iloc[:, 1].values
    
    x_new = np.linspace(x.min(), x.max(), num_points)
    
    try:
        if method == 'linear':
            y_new = np.interp(x_new, x, y)
            
        elif method == 'quadratic':
            # Interpolación cuadrática usando polyfit grado 2
            if len(x) < 3:
                y_new = np.interp(x_new, x, y)
            else:
                degree = min(2, len(x) - 1)
                coeffs = np.polyfit(x, y, degree)
                poly = np.poly1d(coeffs)
                y_new = poly(x_new)
                
        elif method == 'cubic':
            # Interpolación cúbica usando polyfit grado 3
            if len(x) < 4:
                degree = min(len(x) - 1, 2)
                coeffs = np.polyfit(x, y, degree)
                poly = np.poly1d(coeffs)
                y_new = poly(x_new)
            else:
                # Usar spline cúbico por segmentos
                y_new = cubic_spline_interpolation(x, y, x_new)
            
        elif method == 'spline':
            # Spline suavizado
            smoothing = kwargs.get('smoothing', 0.1)
            y_new = smooth_spline_interpolation(x, y, x_new, smoothing)
            
        elif method == 'polynomial':
            degree = min(kwargs.get('poly_degree', 3), len(x) - 1)
            coeffs = np.polyfit(x, y, degree)
            poly = np.poly1d(coeffs)
            y_new = poly(x_new)
            
        elif method == 'savgol':
            # Filtro Savitzky-Golay
            window = kwargs.get('window', 11)
            poly_order = kwargs.get('poly_order', 2)
            y_interp = np.interp(x_new, x, y)
            y_new = savitzky_golay_filter(y_interp, window, poly_order)
        
        elif method == 'moving_average':
            window = kwargs.get('window', 5)
            y_interp = np.interp(x_new, x, y)
            y_new = np.convolve(y_interp, np.ones(window)/window, mode='same')
            
        else:
            # Fallback a lineal
            y_new = np.interp(x_new, x, y)
        
        return pd.DataFrame({
            df.columns[0]: x_new,
            df.columns[1]: y_new
        })
        
    except Exception as e:
        st.error(f"Error en interpolación {method}: {e}")
        y_new = np.interp(x_new, x, y)
        return pd.DataFrame({
            df.columns[0]: x_new,
            df.columns[1]: y_new
        })

def cubic_spline_interpolation(x, y, x_new):
    """Interpolación spline cúbico usando numpy"""
    # Implementación simple de spline cúbico por segmentos
    y_new = []
    for xn in x_new:
        # Encontrar segmento
        idx = np.searchsorted(x, xn)
        if idx == 0:
            idx = 1
        elif idx >= len(x):
            idx = len(x) - 1
        
        # Usar interpolación cúbica local con 4 puntos cercanos
        i_start = max(0, idx - 2)
        i_end = min(len(x), idx + 2)
        
        x_local = x[i_start:i_end]
        y_local = y[i_start:i_end]
        
        if len(x_local) >= 4:
            coeffs = np.polyfit(x_local, y_local, 3)
        elif len(x_local) >= 2:
            coeffs = np.polyfit(x_local, y_local, len(x_local) - 1)
        else:
            coeffs = [y[idx]]
        
        poly = np.poly1d(coeffs)
        y_new.append(poly(xn))
    
    return np.array(y_new)

def smooth_spline_interpolation(x, y, x_new, smoothing=0.1):
    """Spline suavizado usando regresión polinomial local"""
    y_new = []
    n = len(x)
    
    for xn in x_new:
        # Calcular pesos basados en distancia
        distances = np.abs(x - xn)
        bandwidth = (x.max() - x.min()) * smoothing
        weights = np.exp(-(distances ** 2) / (2 * bandwidth ** 2))
        
        # Normalizar pesos
        weights = weights / (np.sum(weights) + 1e-10)
        
        # Regresión polinomial ponderada (grado 2)
        try:
            coeffs = np.polyfit(x, y, 2, w=weights)
            poly = np.poly1d(coeffs)
            y_new.append(poly(xn))
        except:
            # Fallback a interpolación lineal ponderada
            y_new.append(np.sum(weights * y))
    
    return np.array(y_new)

def savitzky_golay_filter(y, window_length, polyorder):
    """Filtro Savitzky-Golay implementado con numpy"""
    if window_length % 2 == 0:
        window_length += 1
    
    if window_length > len(y):
        window_length = len(y) if len(y) % 2 == 1 else len(y) - 1
    
    if window_length < 3:
        return y
    
    half_window = window_length // 2
    
    # Crear matriz de Vandermonde para ajuste polinomial
    y_smoothed = np.copy(y)
    
    for i in range(len(y)):
        # Determinar ventana
        start = max(0, i - half_window)
        end = min(len(y), i + half_window + 1)
        
        # Ajustar polinomio en la ventana
        x_window = np.arange(end - start)
        y_window = y[start:end]
        
        if len(x_window) > polyorder:
            coeffs = np.polyfit(x_window, y_window, polyorder)
            poly = np.poly1d(coeffs)
            # Evaluar en el punto central
            center_idx = i - start
            y_smoothed[i] = poly(center_idx)
    
    return y_smoothed

def create_residuals_plot(original_df: pd.DataFrame, interpolated_df: pd.DataFrame):
    """Crear gráfico de residuos"""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        
        x_orig = original_df.iloc[:, 0].values
        y_orig = original_df.iloc[:, 1].values
        
        x_interp = interpolated_df.iloc[:, 0].values
        y_interp = interpolated_df.iloc[:, 1].values
        
        # Calcular residuos
        y_predicted = np.interp(x_orig, x_interp, y_interp)
        residuals = y_orig - y_predicted
        
        # Crear subplots
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Residuos vs X', 'Distribución de Residuos')
        )
        
        # Residuos vs X
        fig.add_trace(
            go.Scatter(x=x_orig, y=residuals, mode='markers', name='Residuos',
                      marker=dict(size=8, color='#1f77b4')),
            row=1, col=1
        )
        fig.add_hline(y=0, line_dash="dash", line_color="red", row=1, col=1)
        
        # Histograma de residuos
        fig.add_trace(
            go.Histogram(x=residuals, name='Distribución', nbinsx=20,
                        marker=dict(color='#1f77b4')),
            row=1, col=2
        )
        
        fig.update_layout(
            height=300,
            showlegend=False,
            template="plotly_white"
        )
        
        return fig
    except:
        return None

def calculate_metrics(original_df: pd.DataFrame, interpolated_df: pd.DataFrame) -> Dict[str, float]:
    """Calcular métricas de calidad"""
    try:
        x_orig = original_df.iloc[:, 0].values
        y_orig = original_df.iloc[:, 1].values
        
        x_interp = interpolated_df.iloc[:, 0].values
        y_interp = interpolated_df.iloc[:, 1].values
        
        # Interpolar en puntos originales
        y_predicted = np.interp(x_orig, x_interp, y_interp)
        
        # Métricas básicas
        mse = np.mean((y_orig - y_predicted) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(y_orig - y_predicted))
        max_error = np.max(np.abs(y_orig - y_predicted))
        
        # R² Score (coeficiente de determinación)
        ss_res = np.sum((y_orig - y_predicted) ** 2)
        ss_tot = np.sum((y_orig - np.mean(y_orig)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-10))
        
        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y_orig - y_predicted) / (np.abs(y_orig) + 1e-10))) * 100
        
        return {
            'R² Score': float(r2),
            'RMSE': float(rmse),
            'MAE': float(mae),
            'MAPE (%)': float(mape),
            'Error Máximo': float(max_error),
            'Puntos': len(interpolated_df)
        }
    except Exception as e:
        return {}

def main():
    # Encabezado
    st.markdown("""
    <div class="main-header">
        <h1>📈 Editor Avanzado de Curvas y Datos</h1>
        <p>Interpola, edita y analiza tus datos con múltiples métodos de interpolación</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("🛠️ Controles")
        
        st.subheader("📁 Cargar Datos")
        
        # Opción 1: Cargar CSV
        uploaded_file = st.file_uploader(
            "Subir archivo CSV",
            type=['csv'],
            help="CSV con al menos 2 columnas numéricas"
        )
        
        if uploaded_file:
            try:
                df = pd.read_csv(uploaded_file)
                # Tomar primeras 2 columnas numéricas
                numeric_cols = df.select_dtypes(include=[np.number]).columns[:2]
                if len(numeric_cols) >= 2:
                    st.session_state.current_df = df[numeric_cols].copy()
                    st.session_state.current_df.columns = ['X', 'Y']
                    st.success(f"✅ Cargado: {len(df)} puntos")
                else:
                    st.error("El CSV necesita al menos 2 columnas numéricas")
            except Exception as e:
                st.error(f"Error al cargar CSV: {e}")
        
        # Opción 2: Datos de ejemplo
        if st.button("📊 Generar Datos de Ejemplo"):
            x = np.linspace(0, 10, 20)
            y = np.sin(x) * np.exp(-x/10) + np.random.normal(0, 0.1, 20)
            st.session_state.current_df = pd.DataFrame({'X': x, 'Y': y})
            st.success("✅ Datos de ejemplo generados")
            st.rerun()
    
    # Contenido principal
    if st.session_state.current_df is not None:
        show_main_interface()
    else:
        show_welcome_screen()

def show_welcome_screen():
    """Pantalla de bienvenida"""
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("""
        ### 🚀 Comienza cargando tus datos
        
        **Características principales:**
        
        - 📊 **Interpolación múltiple**: Lineal, polinomial, media móvil
        - ✏️ **Editor interactivo**: Modifica y añade datos
        - 📈 **Visualización avanzada**: Gráficos interactivos
        - 💾 **Exportación**: Descarga en CSV o Excel
        - 📋 **Comparación**: Analiza diferentes métodos
        
        **Opciones para empezar:**
        1. Sube un archivo CSV desde el sidebar
        2. Genera datos de ejemplo para probar
        3. Crea datos manualmente en el editor
        """)

def show_main_interface():
    """Interfaz principal"""
    
    tabs = st.tabs([
        "📊 Visualización", 
        "🔧 Editor de Datos", 
        "🎯 Interpolación", 
        "📋 Comparación", 
        "💾 Exportar"
    ])
    
    with tabs[0]:
        show_visualization_tab()
    
    with tabs[1]:
        show_data_editor_tab()
    
    with tabs[2]:
        show_interpolation_tab()
    
    with tabs[3]:
        show_comparison_tab()
    
    with tabs[4]:
        show_export_tab()

def show_visualization_tab():
    """Pestaña de visualización"""
    
    # Controles de visualización en expander
    with st.expander("⚙️ Controles de Visualización", expanded=False):
        col_a, col_b, col_c = st.columns(3)
        
        with col_a:
            line_color = st.color_picker("Color de línea", "#1f77b4", key="viz_color")
            line_width = st.slider("Grosor de línea", 1, 5, 2, key="viz_width")
        
        with col_b:
            show_points = st.checkbox("Mostrar puntos", value=True, key="viz_points")
            point_size = st.slider("Tamaño de puntos", 4, 16, 8, key="viz_psize")
        
        with col_c:
            show_grid = st.checkbox("Mostrar cuadrícula", value=True, key="viz_grid")
            plot_height = st.slider("Altura del gráfico", 400, 800, 500, 50, key="viz_height")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.subheader("📈 Gráfico de Datos")
        
        df = st.session_state.current_df
        
        # Crear gráfico simple con matplotlib/altair si plotly no está disponible
        try:
            import plotly.graph_objects as go
            
            mode = 'lines+markers' if show_points else 'lines'
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df.iloc[:, 0],
                y=df.iloc[:, 1],
                mode=mode,
                name='Datos Originales',
                line=dict(color=line_color, width=line_width),
                marker=dict(size=point_size, color=line_color)
            ))
            
            fig.update_layout(
                title="Datos Actuales",
                xaxis_title=df.columns[0],
                yaxis_title=df.columns[1],
                template="plotly_white",
                hovermode='x unified',
                height=plot_height,
                showlegend=True,
                xaxis=dict(showgrid=show_grid),
                yaxis=dict(showgrid=show_grid)
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
        except ImportError:
            # Fallback a line_chart de streamlit
            st.line_chart(df.set_index(df.columns[0]))
    
    with col2:
        st.subheader("ℹ️ Estadísticas")
        
        df = st.session_state.current_df
        
        st.metric("Puntos totales", len(df))
        st.metric(f"{df.columns[0]} - Rango", 
                 f"{df.iloc[:,0].min():.2f} - {df.iloc[:,0].max():.2f}")
        st.metric(f"{df.columns[1]} - Rango", 
                 f"{df.iloc[:,1].min():.2f} - {df.iloc[:,1].max():.2f}")
        
        st.subheader("📊 Resumen")
        st.dataframe(df.describe(), use_container_width=True)

def show_data_editor_tab():
    """Editor de datos"""
    st.subheader("🔧 Editor de Datos Interactivo")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        edited_df = st.data_editor(
            st.session_state.current_df,
            use_container_width=True,
            num_rows="dynamic",
            key="data_editor"
        )
        
        if not edited_df.equals(st.session_state.current_df):
            st.session_state.current_df = edited_df
            st.rerun()
    
    with col2:
        st.subheader("🛠️ Herramientas")
        
        if st.button("➕ Añadir 5 filas", use_container_width=True):
            new_rows = pd.DataFrame({
                col: [0.0] * 5 for col in st.session_state.current_df.columns
            })
            st.session_state.current_df = pd.concat([
                st.session_state.current_df, 
                new_rows
            ], ignore_index=True)
            st.rerun()
        
        if st.button("🗑️ Eliminar duplicados", use_container_width=True):
            st.session_state.current_df = st.session_state.current_df.drop_duplicates()
            st.rerun()
        
        if st.button("📊 Ordenar por X", use_container_width=True):
            st.session_state.current_df = st.session_state.current_df.sort_values(
                st.session_state.current_df.columns[0]
            ).reset_index(drop=True)
            st.rerun()

def show_interpolation_tab():
    """Pestaña de interpolación"""
    st.subheader("🎯 Interpolación Avanzada")
    
    if len(st.session_state.current_df) < 2:
        st.warning("⚠️ Necesitas al menos 2 puntos para interpolar")
        return
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("⚙️ Configuración")
        
        num_points = st.slider(
            "Número de puntos interpolados",
            50, 1000, 300, 50
        )
        
        methods = {
            'linear': 'Lineal',
            'quadratic': 'Cuadrática',
            'cubic': 'Cúbica',
            'spline': 'Spline Suavizado',
            'polynomial': 'Polinomial (grado personalizable)',
            'savgol': 'Savitzky-Golay',
            'moving_average': 'Media Móvil'
        }
        
        selected_methods = st.multiselect(
            "Métodos de interpolación",
            list(methods.keys()),
            default=['linear', 'cubic', 'spline'],
            format_func=lambda x: methods[x]
        )
        
        st.divider()
        st.subheader("🔧 Parámetros Específicos")
        
        # Parámetros por método
        poly_degree = 3
        window = 5
        poly_order = 2
        smoothing = 0.1
        
        if 'polynomial' in selected_methods:
            poly_degree = st.slider("Grado polinomial", 2, 10, 3, key="poly_deg")
        
        if 'moving_average' in selected_methods:
            window = st.slider("Ventana media móvil", 3, 21, 5, 2, key="ma_window")
        
        if 'savgol' in selected_methods:
            st.markdown("**Filtro Savitzky-Golay:**")
            window = st.slider("Ventana", 5, 51, 11, 2, key="sg_window")
            poly_order = st.slider("Orden polinomial", 1, 5, 2, key="sg_order")
        
        if 'spline' in selected_methods:
            smoothing = st.slider("Factor de suavizado spline", 0.01, 0.5, 0.1, 0.01, key="spline_smooth")
        
        if st.button("🚀 Calcular Interpolaciones", use_container_width=True):
            with st.spinner("Calculando..."):
                results = {}
                for method in selected_methods:
                    results[method] = apply_interpolation(
                        st.session_state.current_df,
                        method,
                        num_points,
                        poly_degree=poly_degree,
                        window=window,
                        poly_order=poly_order,
                        smoothing=smoothing
                    )
                st.session_state.interpolation_results = results
                st.success("✅ Interpolaciones completadas")
    
    with col2:
        st.subheader("📈 Resultados")
        
        if st.session_state.interpolation_results:
            try:
                import plotly.graph_objects as go
                
                fig = go.Figure()
                
                # Datos originales
                df = st.session_state.current_df
                fig.add_trace(go.Scatter(
                    x=df.iloc[:, 0],
                    y=df.iloc[:, 1],
                    mode='markers',
                    name='Datos Originales',
                    marker=dict(size=10, color='black')
                ))
                
                # Resultados interpolados
                colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
                for i, (method, df_interp) in enumerate(st.session_state.interpolation_results.items()):
                    fig.add_trace(go.Scatter(
                        x=df_interp.iloc[:, 0],
                        y=df_interp.iloc[:, 1],
                        mode='lines',
                        name=methods.get(method, method),
                        line=dict(color=colors[i % len(colors)], width=2)
                    ))
                
                fig.update_layout(
                    title="Comparación de Métodos",
                    xaxis_title=df.columns[0],
                    yaxis_title=df.columns[1],
                    template="plotly_white",
                    hovermode='x unified',
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
            except ImportError:
                st.info("📊 Resultados calculados. Instala plotly para visualización avanzada.")
        else:
            st.info("👆 Configura y ejecuta la interpolación para ver resultados")

def show_comparison_tab():
    """Pestaña de comparación"""
    st.subheader("📋 Comparación Detallada")
    
    if not st.session_state.interpolation_results:
        st.info("🎯 Realiza interpolaciones primero para ver comparaciones")
        return
    
    # Crear tabs para diferentes vistas
    comp_tabs = st.tabs(["📊 Tabla de Métricas", "🎨 Vista Galería", "🔍 Análisis Individual"])
    
    with comp_tabs[0]:
        # Tabla de métricas
        st.subheader("Comparación de Métricas")
        metrics_data = []
        for method, df_interp in st.session_state.interpolation_results.items():
            metrics = calculate_metrics(st.session_state.current_df, df_interp)
            metrics['Método'] = method.capitalize()
            # Reordenar para poner Método primero
            metrics = {'Método': metrics.pop('Método'), **metrics}
            metrics_data.append(metrics)
        
        if metrics_data:
            metrics_df = pd.DataFrame(metrics_data)
            st.dataframe(metrics_df, use_container_width=True)
            
            # Destacar el mejor método
            if len(metrics_df) > 0 and 'R² Score' in metrics_df.columns:
                best_idx = metrics_df['R² Score'].idxmax()
                best_method = metrics_df.loc[best_idx, 'Método']
                best_r2 = metrics_df.loc[best_idx, 'R² Score']
                st.success(f"🏆 Mejor método (R² más alto): **{best_method}** (R² = {best_r2:.4f})")
    
    with comp_tabs[1]:
        # Vista galería - todos los métodos en grid
        st.subheader("Vista Galería - Todos los Métodos")
        
        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
            
            n_methods = len(st.session_state.interpolation_results)
            n_cols = min(2, n_methods)
            n_rows = (n_methods + n_cols - 1) // n_cols
            
            method_names = {
                'linear': 'Lineal', 'quadratic': 'Cuadrática', 'cubic': 'Cúbica',
                'spline': 'Spline', 'polynomial': 'Polinomial',
                'savgol': 'Savitzky-Golay', 'moving_average': 'Media Móvil'
            }
            
            fig = make_subplots(
                rows=n_rows, cols=n_cols,
                subplot_titles=[method_names.get(m, m.capitalize()) 
                               for m in st.session_state.interpolation_results.keys()]
            )
            
            for idx, (method, df_interp) in enumerate(st.session_state.interpolation_results.items()):
                row = idx // n_cols + 1
                col = idx % n_cols + 1
                
                # Datos originales
                fig.add_trace(
                    go.Scatter(
                        x=st.session_state.current_df.iloc[:, 0],
                        y=st.session_state.current_df.iloc[:, 1],
                        mode='markers',
                        name='Original',
                        marker=dict(size=6, color='black'),
                        showlegend=(idx == 0)
                    ),
                    row=row, col=col
                )
                
                # Interpolación
                fig.add_trace(
                    go.Scatter(
                        x=df_interp.iloc[:, 0],
                        y=df_interp.iloc[:, 1],
                        mode='lines',
                        name=method_names.get(method, method),
                        line=dict(width=2),
                        showlegend=False
                    ),
                    row=row, col=col
                )
            
            fig.update_layout(
                height=300 * n_rows,
                template="plotly_white",
                showlegend=True
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Error al crear galería: {e}")
    
    with comp_tabs[2]:
        # Análisis individual con residuos
        st.subheader("Análisis Detallado por Método")
        
        method_names = {
            'linear': 'Lineal', 'quadratic': 'Cuadrática', 'cubic': 'Cúbica',
            'spline': 'Spline', 'polynomial': 'Polinomial',
            'savgol': 'Savitzky-Golay', 'moving_average': 'Media Móvil'
        }
        
        selected_method = st.selectbox(
            "Seleccionar método para análisis",
            list(st.session_state.interpolation_results.keys()),
            format_func=lambda x: method_names.get(x, x.capitalize())
        )
        
        if selected_method:
            df_interp = st.session_state.interpolation_results[selected_method]
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Métricas de Calidad**")
                metrics = calculate_metrics(st.session_state.current_df, df_interp)
                for key, value in metrics.items():
                    if key != 'Puntos':
                        if isinstance(value, float):
                            st.metric(key, f"{value:.4f}")
                        else:
                            st.metric(key, value)
            
            with col2:
                st.markdown("**Información del Método**")
                st.metric("Puntos generados", len(df_interp))
                st.metric("Puntos originales", len(st.session_state.current_df))
                st.metric("Factor de densidad", f"{len(df_interp) / len(st.session_state.current_df):.1f}x")
            
            # Gráfico de residuos
            st.markdown("**Análisis de Residuos**")
            residuals_fig = create_residuals_plot(st.session_state.current_df, df_interp)
            if residuals_fig:
                st.plotly_chart(residuals_fig, use_container_width=True)
            else:
                st.info("No se pudo generar el gráfico de residuos")


if __name__ == "__main__":
    main()
