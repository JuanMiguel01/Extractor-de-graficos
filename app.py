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
            
        elif method == 'polynomial':
            degree = min(kwargs.get('poly_degree', 3), len(x) - 1)
            coeffs = np.polyfit(x, y, degree)
            poly = np.poly1d(coeffs)
            y_new = poly(x_new)
        
        elif method == 'moving_average':
            window = kwargs.get('window', 5)
            # Primero interpolar linealmente
            y_interp = np.interp(x_new, x, y)
            # Aplicar media móvil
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

def calculate_metrics(original_df: pd.DataFrame, interpolated_df: pd.DataFrame) -> Dict[str, float]:
    """Calcular métricas de calidad"""
    try:
        x_orig = original_df.iloc[:, 0].values
        y_orig = original_df.iloc[:, 1].values
        
        x_interp = interpolated_df.iloc[:, 0].values
        y_interp = interpolated_df.iloc[:, 1].values
        
        # Interpolar en puntos originales
        y_predicted = np.interp(x_orig, x_interp, y_interp)
        
        # Métricas
        mse = np.mean((y_orig - y_predicted) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(y_orig - y_predicted))
        
        return {
            'RMSE': float(rmse),
            'MAE': float(mae),
            'Puntos': len(interpolated_df)
        }
    except:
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
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.subheader("📈 Gráfico de Datos")
        
        df = st.session_state.current_df
        
        # Crear gráfico simple con matplotlib/altair si plotly no está disponible
        try:
            import plotly.graph_objects as go
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df.iloc[:, 0],
                y=df.iloc[:, 1],
                mode='lines+markers',
                name='Datos Originales',
                line=dict(color='#1f77b4', width=2),
                marker=dict(size=8)
            ))
            
            fig.update_layout(
                title="Datos Actuales",
                xaxis_title=df.columns[0],
                yaxis_title=df.columns[1],
                template="plotly_white",
                hovermode='x unified',
                height=500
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
            'polynomial': 'Polinomial',
            'moving_average': 'Media Móvil'
        }
        
        selected_methods = st.multiselect(
            "Métodos de interpolación",
            list(methods.keys()),
            default=['linear', 'polynomial'],
            format_func=lambda x: methods[x]
        )
        
        # Parámetros específicos
        poly_degree = 3
        window = 5
        
        if 'polynomial' in selected_methods:
            poly_degree = st.slider("Grado polinomial", 2, 10, 3)
        
        if 'moving_average' in selected_methods:
            window = st.slider("Ventana media móvil", 3, 21, 5, 2)
        
        if st.button("🚀 Calcular Interpolaciones", use_container_width=True):
            with st.spinner("Calculando..."):
                results = {}
                for method in selected_methods:
                    results[method] = apply_interpolation(
                        st.session_state.current_df,
                        method,
                        num_points,
                        poly_degree=poly_degree,
                        window=window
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
    
    # Tabla de métricas
    metrics_data = []
    for method, df_interp in st.session_state.interpolation_results.items():
        metrics = calculate_metrics(st.session_state.current_df, df_interp)
        metrics['Método'] = method.capitalize()
        metrics_data.append(metrics)
    
    if metrics_data:
        metrics_df = pd.DataFrame(metrics_data)
        st.dataframe(metrics_df, use_container_width=True)

def show_export_tab():
    """Pestaña de exportación"""
    st.subheader("💾 Exportar Datos")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📄 Datos Originales")
        
        csv = st.session_state.current_df.to_csv(index=False)
        st.download_button(
            label="📥 Descargar CSV",
            data=csv,
            file_name="datos_originales.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    with col2:
        st.subheader("📊 Datos Interpolados")
        
        if st.session_state.interpolation_results:
            # Combinar todos los resultados
            combined = st.session_state.current_df.copy()
            combined['Tipo'] = 'Original'
            
            for method, df_interp in st.session_state.interpolation_results.items():
                df_copy = df_interp.copy()
                df_copy['Tipo'] = method.capitalize()
                combined = pd.concat([combined, df_copy], ignore_index=True)
            
            csv = combined.to_csv(index=False)
            st.download_button(
                label="📥 Descargar Todos los Datos",
                data=csv,
                file_name="datos_completos.csv",
                mime="text/csv",
                use_container_width=True
            )

if __name__ == "__main__":
    main()
