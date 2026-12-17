# Google Colab

1. Download the supplied wheel and `examples/Google_Colab_Quickstart.ipynb`.
2. Open https://colab.research.google.com/ and upload the notebook.
3. Run the first installation cell and select the wheel when prompted. The notebook installs the local artifact; it does not depend on a public PyPI release.
4. Run all cells. For the optional PyTorch demo, choose a GPU runtime if available; CPU also works. TensorFlow and PyTorch availability depends on the runtime. No GPU is required for the core audit.
5. Inspect the generated audit HTML and JSON. Download the reports using the final cell.

Local alternative: install the wheel in a Python environment, then open the notebook. The install cell detects an already-installed matching release. No Google account credentials are requested or stored by the package. Do not upload sensitive research datasets to cloud notebooks without authorization.

The notebook is prepared for Colab; its local analysis cells are smoke-tested separately. The actual hosted runtime and upload/download UI have not been tested here.
