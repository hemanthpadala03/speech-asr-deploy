"""Everything in one process, used by the Docker image and for local runs.

  /         web app (upload or record -> transcript -> ask the agent)
  /docs     Swagger page for the REST API
  /demo     the older Gradio demo, if gradio is installed
"""

from asrserve.api.main import app

try:
    import gradio as gr

    from asrserve.ui import CSS, THEME, build_demo

    app = gr.mount_gradio_app(app, build_demo(), path="/demo", theme=THEME, css=CSS)
except ImportError:  # gradio is an optional extra
    pass
