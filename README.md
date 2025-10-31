# model-opti

This tool is used to fix the ONNX model issues.

installation:
    ```
    pip install -e .
    ```

usage:
    1. fix fp16 in int8 quantization with scale float32 issuses
    ```
    onnx_fix_fp16 -i input.onnx -o output.onnx

    ```

developer:
    expose the tool as a command line tool:
    ```
    [project.scripts]
    onnx_fix_fp16 = "model_opti.tools.onnx_fix_fp16:main"
    ```
