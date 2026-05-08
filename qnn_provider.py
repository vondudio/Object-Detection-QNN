import onnxruntime as ort
import onnxruntime_qnn as qnn


def register_qnn_provider():
    ep_name = qnn.get_ep_name()
    if ep_name not in ort.get_available_providers():
        ort.register_execution_provider_library(ep_name, qnn.get_library_path())

    if ep_name not in ort.get_available_providers():
        raise RuntimeError(f"{ep_name} was not available after registering {qnn.get_library_path()}")

    return ep_name


def create_qnn_session_options():
    ep_name = register_qnn_provider()
    npu_devices = [
        ep_device
        for ep_device in ort.get_ep_devices()
        if ep_device.ep_name == ep_name and ep_device.device.type == ort.OrtHardwareDeviceType.NPU
    ]
    if not npu_devices:
        raise RuntimeError(f"No NPU device was reported for {ep_name}")

    session_options = ort.SessionOptions()
    session_options.add_provider_for_devices(npu_devices, {'backend_path': qnn.get_qnn_htp_path()})
    return session_options
