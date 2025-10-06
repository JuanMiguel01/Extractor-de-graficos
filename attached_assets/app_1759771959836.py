import dash
from dash import dcc, html, Input, Output, State, dash_table
import base64
import io
import pandas as pd
from PIL import Image
import plotly.graph_objects as go
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter

# Importa tu función principal desde extractor.py
from extractor import process_image_to_interactive_plot
# En app.py
import requests

# URL donde se está ejecutando tu API
API_URL = "http://127.0.0.1:8000/process-image/"

# ==============================
# Funciones de utilidad para la App
# ==============================

def apply_smoothing_and_interpolation(df, smooth_factor=0.1, interp_method='linear', num_points=300):
    if df is None or len(df) < 3:
        return pd.DataFrame() # Devuelve un DF vacío si no hay datos

    try:
        df_numeric = df.apply(pd.to_numeric, errors='coerce').dropna()
        if len(df_numeric) < 3: return df_numeric

        df_sorted = df_numeric.sort_values(by=df_numeric.columns[0]).reset_index(drop=True)
        x = df_sorted.iloc[:, 0]
        y = df_sorted.iloc[:, 1]

        window_length = int(len(df_sorted) * smooth_factor)
        if window_length % 2 == 0: window_length += 1
        if window_length > len(df_sorted): window_length = max(3, len(df_sorted) - (1 if len(df_sorted) % 2 == 0 else 0))

        y_smooth = savgol_filter(y, window_length, polyorder=2) if window_length <= len(y) else y
        
        interp_func = interp1d(x, y_smooth, kind=interp_method, fill_value="extrapolate")
        x_new = np.linspace(x.min(), x.max(), num_points)
        y_new = interp_func(x_new)

        return pd.DataFrame({df.columns[0]: x_new, df.columns[1]: y_new})
    except Exception:
        return df # Si algo falla, devuelve el original

# ==============================
# Inicializar la app
# ==============================
# Se añade una hoja de estilos externa. Debes crear una carpeta "assets" y dentro un archivo "style.css".
app = dash.Dash(__name__, suppress_callback_exceptions=True, external_stylesheets=['/assets/style.css'])
server = app.server

# ==============================
# Layout
# ==============================
app.layout = html.Div([
    dcc.Store(id='dataframe-store'),
    dcc.Store(id='image-store'),
    html.Div([
        html.H1("📈 Editor Interactivo de Curvas"),
        html.P("Sube la imagen de un gráfico para extraer, editar y mejorar sus datos.")
    ], className='header'),

    html.Div([
        # Columna Izquierda: Carga y Controles
        html.Div([
            html.Div([
                dcc.Upload(
                    id="upload-img",
                    children=html.Div([
                        html.I(className="fas fa-upload"),
                        " Arrastra una imagen o haz clic"
                    ]),
                    className='upload-box'
                ),
            ], className='card'),

            html.Div([
                html.H3("🛠️ Controles de Edición"),
                html.Label("Modo del Gráfico"),
                dcc.RadioItems(
                    id='graph-mode',
                    options=[
                        {'label': ' Navegar', 'value': 'navigate'},
                        {'label': ' Añadir Puntos', 'value': 'add_points'}
                    ],
                    value='navigate',
                    # Corregido: 'marginRight' en lugar de 'margin-right'
                    labelStyle={'display': 'inline-block', 'marginRight': '20px', 'cursor': 'pointer'}
                ),
                html.Hr(),
                html.Label("Color de la curva"),
                dcc.Dropdown(id="color-dropdown", options=[
                    {"label": "Azul", "value": "#007BFF"}, 
                    {"label": "Rojo", "value": "#DC3545"}, 
                    {"label": "Verde", "value": "#28A745"}, 
                    {"label": "Naranja", "value": "#FD7E14"}
                ], value="#007BFF"),
                html.Hr(),
                html.Label("Suavizado de la curva"),
                dcc.Slider(id="smooth-slider", min=0, max=1, step=0.05, value=0.2, marks={i/10: str(i/10) for i in range(11)}),
                html.Hr(),
                html.Label("Método de Interpolación"),
                dcc.Dropdown(id='interpolation-dropdown', options=[
                    {'label': 'Lineal', 'value': 'linear'},
                    {'label': 'Cuadrática', 'value': 'quadratic'},
                    {'label': 'Cúbica', 'value': 'cubic'}
                ], value='linear'),
                html.Hr(),
                html.Label("Tipo de gráfico"),
                dcc.Dropdown(
                    id='chart-type-dropdown',
                    options=[
                        {"label": "Líneas", "value": "line"},
                        {"label": "Barras", "value": "bar"},
                        {"label": "Dispersión", "value": "scatter"},
                        {"label": "Pastel", "value": "pie"},
                        {"label": "Histograma", "value": "histogram"},
                        {"label": "Cajas", "value": "box"}
                    ],
                    value="line"
                ),

            ], className='card')
        ], className='column left-column'),

        # Columna Derecha: Gráfico, Tabla y Exportación
        html.Div([
            html.Div([
                dcc.Loading(
                    id="loading-graph",
                    type="default",
                    children=dcc.Graph(id="graph-output")
                ),
                html.Div(id="info-output", className="info-text")
            ], className='card'),
            
            html.Div([
                 html.H3("📊 Datos Extraídos (Editables)"),
                dash_table.DataTable(
                    id='data-table',
                    editable=True, row_deletable=True, sort_action='native',
                    filter_action='native', page_action='native', page_size=10,
                ),
                html.Button("➕ Añadir Fila", id="add-row-button", n_clicks=0, className='button'),
                html.Hr(),
                html.Button("💾 Exportar a CSV", id="export-csv-button", className='button'),
                dcc.Download(id="download-csv"),
            ], className='card')
        ], className='column right-column'),
    ], className='main-container'),
    html.Div(id='error-output-toast', className='toast') # Para mostrar errores
])

# ==============================
# Callbacks
# ==============================

@app.callback(
    Output('dataframe-store', 'data'),
    Output('image-store', 'data'),
    Output('info-output', 'children'),
    Output('error-output-toast', 'children'),
    Output('error-output-toast', 'style'),
    Input('upload-img', 'contents'),
    State('upload-img', 'filename'),
    prevent_initial_call=True
)
def process_image_and_store_data(content, filename):
    if not content:
        return dash.no_update, dash.no_update, dash.no_update, None, {'display': 'none'}

    try:
        content_type_full, content_string = content.split(',')
        decoded_image = base64.b64decode(content_string)
        
        # Mime type para la API
        mime_type = content_type_full.split(';')[0].split(':')[1]
        
        files = {'file': (filename, decoded_image, mime_type)}
        response = requests.post(API_URL, files=files, timeout=300)
        response.raise_for_status()
        
        api_data = response.json()
        df = pd.DataFrame(api_data['data'])
        info_text = f"✔️ Tipo: {api_data['chart_type']} (Score: {api_data['chart_score']:.2f}) | Archivo: {filename}"
        
        
        return {
                "data": df.to_dict('records'),
            "columns": df.columns.tolist()
        }, content_string, info_text, None, {'display': 'none'}

        
    except requests.exceptions.RequestException as e:
        detail = ""
        if hasattr(e, 'response') and e.response is not None:
            try:
                detail = e.response.json().get('detail', '')
            except:
                detail = e.response.text
        error_msg = f"❌ Error de comunicación con la API: {e}. Detalle: {detail}"
        # ¡Corregido! Ahora devuelve 5 valores, el segundo es 'None' o un valor por defecto.
        return None, None, "", error_msg, {'display': 'block', 'backgroundColor': '#DC3545'}
        
    except Exception as e:
        error_msg = f"❌ Error inesperado: {e}"
        # ¡Corregido! Ahora devuelve 5 valores.
        return None, None, "", error_msg, {'display': 'block', 'backgroundColor': '#DC3545'}
@app.callback(
    Output('data-table', 'data'),
    Output('data-table', 'columns'),
    Input('dataframe-store', 'data')
)
def update_editable_table(data):
    if not data or 'data' not in data:
        return [], []
    df = pd.DataFrame(data['data'])
    columns = [{"name": i, "id": i, "deletable": True, "renamable": True} for i in df.columns]
    return df.to_dict('records'), columns


@app.callback(
    Output('dataframe-store', 'data', allow_duplicate=True),
    [Input('add-row-button', 'n_clicks'),
     Input('graph-output', 'clickData'),
     Input('data-table', 'data')],
    [State('dataframe-store', 'data'),
     State('data-table', 'columns'),
     State('graph-mode', 'value')],
    prevent_initial_call=True
)
def update_data_store(n_clicks, clickData, table_data, stored_data, columns, mode):
    triggered_id = dash.callback_context.triggered[0]['prop_id'].split('.')[0]
    
    # Intenta cargar los datos del store. Si no existen, crea un DataFrame vacío.
    if stored_data and 'data' in stored_data:
        df = pd.DataFrame(stored_data['data'])
    else:
        df = pd.DataFrame()

    if triggered_id == 'add-row-button':
        if columns:
            # Asegúrate de que `columns` tenga la estructura correcta para un diccionario
            col_names = [col['id'] for col in columns]
            new_row = {col: 0 for col in col_names}
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    elif triggered_id == 'graph-output' and mode == 'add_points' and clickData:
        if not df.empty:
            point = clickData['points'][0]
            new_row = {df.columns[0]: point['x'], df.columns[1]: point['y']}
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        
    elif triggered_id == 'data-table':
        # La tabla se actualizó, usamos esos datos directamente
        df = pd.DataFrame(table_data)

    # Devuelve el resultado en el formato de diccionario esperado
    return {
    "data": df.to_dict('records'),
    "columns": df.columns.tolist()
}

@app.callback(
    Output('graph-output', 'figure'),
    [
        Input('dataframe-store', 'data'),
        Input('image-store', 'data'),
        Input('color-dropdown', 'value'),
        Input('smooth-slider', 'value'),
        Input('interpolation-dropdown', 'value'),
        Input('graph-mode', 'value'),
        Input('chart-type-dropdown', 'value')   # <-- nuevo input
    ]
)
def update_graph(data, image_data, color, smooth_factor, interp_method, graph_mode, chart_type):
    if not data or 'data' not in data or not data['data']:
        fig = go.Figure()
        fig.update_layout(
            title="Sube una imagen para empezar",
            xaxis_title="X",
            yaxis_title="Y",
            template="plotly_white"
        )
        return fig

    df_original = pd.DataFrame(data['data'])
    df_processed = apply_smoothing_and_interpolation(df_original.copy(), smooth_factor, interp_method)

    fig = go.Figure()

    # Imagen de fondo
    if image_data:
        if ',' in image_data:
            img_src = image_data.split(',')[1]
        else:
            img_src = image_data
        fig.add_layout_image(
    source=image_data,
    xref="x", yref="y",
    x=df_original.iloc[:,0].min(),
    y=df_original.iloc[:,1].max(),
    sizex=df_original.iloc[:,0].max() - df_original.iloc[:,0].min(),
    sizey=df_original.iloc[:,1].max() - df_original.iloc[:,1].min(),
    sizing="stretch",
    opacity=0.5,
    layer="below"
)


    # --- Dibujo según tipo de gráfico seleccionado ---
    if chart_type == "line":
        if not df_processed.empty:
            fig.add_trace(go.Scatter(x=df_processed.iloc[:, 0], y=df_processed.iloc[:, 1],
                                     mode='lines', name='Curva Procesada',
                                     line=dict(color=color, width=3)))
        if not df_original.empty:
            fig.add_trace(go.Scatter(x=df_original.iloc[:, 0], y=df_original.iloc[:, 1],
                                     mode='markers', name='Puntos de Control',
                                     marker=dict(color='#343A40', size=8,
                                                 symbol='circle-open',
                                                 line=dict(width=2))))
    elif chart_type == "bar":
        fig.add_trace(go.Bar(x=df_original.iloc[:, 0], y=df_original.iloc[:, 1],
                             name="Barras", marker=dict(color=color)))
    elif chart_type == "scatter":
        fig.add_trace(go.Scatter(x=df_original.iloc[:, 0], y=df_original.iloc[:, 1],
                                 mode="markers", marker=dict(color=color, size=8)))
    elif chart_type == "pie":
        if df_original.shape[1] >= 2:
            fig = go.Figure(go.Pie(labels=df_original.iloc[:, 0], values=df_original.iloc[:, 1]))
    elif chart_type == "histogram":
        fig = go.Figure(go.Histogram(x=df_original.iloc[:, 0], marker=dict(color=color)))
    elif chart_type == "box":
        fig = go.Figure(go.Box(y=df_original.iloc[:, 1], marker=dict(color=color)))

    # Layout
    fig.update_layout(
        title="Edita los puntos en la tabla o directamente en el gráfico",
        xaxis_title=df_original.columns[0] if not df_original.empty else 'X',
        yaxis_title=df_original.columns[1] if not df_original.empty else 'Y',
        template="plotly_white",
        dragmode='pan' if graph_mode == 'navigate' else 'click',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        margin=dict(l=40, r=20, t=60, b=40),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )
    return fig

@app.callback(
    Output("download-csv", "data"),
    Input("export-csv-button", "n_clicks"),
    State("dataframe-store", "data"),
    prevent_initial_call=True,
)
def export_csv(n_clicks, data):
    if data:
        df = pd.DataFrame(data)
        return dcc.send_data_frame(df.to_csv, "curva_editada.csv", index=False)

if __name__ == "__main__":
    app.run(debug=True)
