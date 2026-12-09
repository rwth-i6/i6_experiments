"""
Contains the serializers for the ReturnnConfig epilog which write the model import and task functions import
including serializing their parameters.
"""
from typing import Any, Dict, Optional

from i6_experiments.common.setups.returnn_pytorch.serialization import Collection
from i6_experiments.common.setups.serialization import ExternalImport, Import, PartialImport

from . import PACKAGE
from .default_tools import I6_MODELS_REPO_PATH, I6_NATIVE_OPS_REPO_PATH, TORCH_MEMRISTOR_PATH, rasr_binary_path, I6_CORE_REPO_PATH, TORCH_MEMRISTOR_PATH_v2, TORCH_MEMRISTOR_PATH_v3, TORCH_MEMRISTOR_PATH_v4, TORCH_MEMRISTOR_PATH_v5, TORCH_MEMRISTOR_PATH_v6, TORCH_MEMRISTOR_PATH_v7, TORCH_MEMRISTOR_PATH_v8, TORCH_MEMRISTOR_PATH_v9, TORCH_MEMRISTOR_PATH_v10, TORCH_MEMRISTOR_PATH_ENERGY


def serialize_training(
    network_module: str,
    net_args: Dict[str, Any],
    unhashed_net_args: Optional[Dict[str, Any]] = None,
    include_native_ops=False,
    import_memristor: bool = False,
    debug: bool = False,
) -> Collection:
    """
    Helper function to create the serialization collection

    :param network_module: path to the pytorch config file containing Model
    :param net_args: arguments for the model
    :param unhashed_net_args: as above but not hashed
    :param include_native_ops: include the i6_native_ops for e.g. Fast-Baum-Welch or Warp-RNNT
    :param import_memristor: make synaptogen_ml importable in the training job (same
        pin selection values as serialize_forward); needed e.g. for training-time
        SynaptogenPoolNoiseConfig. Default False keeps the serialization (and thus
        existing training hashes) unchanged.
    :param debug: run training in debug mode: linking from recipe instead of copy
    :return: Collection object to be added to the ReturnnConfig epilog
    """
    package = PACKAGE + ".pytorch_networks"

    pytorch_model_import = PartialImport(
        code_object_path=package + ".%s.Model" % network_module,
        unhashed_package_root=PACKAGE,
        hashed_arguments=net_args,
        unhashed_arguments=unhashed_net_args or {},
        import_as="get_model",
    )
    pytorch_train_step = Import(
        code_object_path=package + ".%s.train_step" % network_module, unhashed_package_root=PACKAGE
    )
    i6_models = ExternalImport(import_path=I6_MODELS_REPO_PATH)

    serializer_objects = [
        i6_models,
        pytorch_model_import,
        pytorch_train_step,
    ]

    if import_memristor is True:
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH)
        serializer_objects.insert(1, memristor_modules)
    elif import_memristor == "new":
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH_v2)
        serializer_objects.insert(1, memristor_modules)
    elif import_memristor == "new_v3":
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH_v3)
        serializer_objects.insert(1, memristor_modules)
    elif import_memristor == "new_v4":
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH_v4)
        serializer_objects.insert(1, memristor_modules)
    elif import_memristor == "new_v5":
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH_v5)
        serializer_objects.insert(1, memristor_modules)
    elif import_memristor == "new_v6":
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH_v6)
        serializer_objects.insert(1, memristor_modules)
    elif import_memristor == "new_v7":
        assert TORCH_MEMRISTOR_PATH_v7 is not None, "fill TORCH_MEMRISTOR_PATH_v7_COMMIT in default_tools.py"
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH_v7)
        serializer_objects.insert(1, memristor_modules)
    elif import_memristor == "new_v8":
        assert TORCH_MEMRISTOR_PATH_v8 is not None, "fill TORCH_MEMRISTOR_PATH_v8_COMMIT in default_tools.py"
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH_v8)
        serializer_objects.insert(1, memristor_modules)
    elif import_memristor == "new_v9":
        assert TORCH_MEMRISTOR_PATH_v9 is not None, "fill TORCH_MEMRISTOR_PATH_v9_COMMIT in default_tools.py"
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH_v9)
        serializer_objects.insert(1, memristor_modules)
    elif import_memristor == "new_v10":
        assert TORCH_MEMRISTOR_PATH_v10 is not None, "fill TORCH_MEMRISTOR_PATH_v10_COMMIT in default_tools.py"
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH_v10)
        serializer_objects.insert(1, memristor_modules)
    elif import_memristor == "energy":
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH_ENERGY)
        serializer_objects.insert(1, memristor_modules)

    if include_native_ops:
        i6_native_ops = ExternalImport(import_path=I6_NATIVE_OPS_REPO_PATH)
        # has to be in the beginning
        serializer_objects.insert(0, i6_native_ops)

    serializer = Collection(
        serializer_objects=serializer_objects,
        make_local_package_copy=not debug,
        packages={
            package,
        },
    )
    return serializer


def serialize_forward(
    network_module: str,
    net_args: Dict[str, Any],
    unhashed_net_args: Optional[Dict[str, Any]] = None,
    forward_module: Optional[str] = None,
    forward_step_name: str = "forward",
    forward_init_args: Optional[Dict[str, Any]] = None,
    unhashed_forward_init_args: Optional[Dict[str, Any]] = None,
    include_native_ops=False,
    import_memristor: bool = False,
    debug: bool = False,
    run_rasr: bool = False
):
    """
    Serialize for a forward job. Can be used e.g. for search or prior computation.

    :param network_module: path to the pytorch config file containing Model
    :param net_args: arguments for the model
    :param unhashed_net_args: as above but not hashed
    :param forward_module: optionally define a module file which contains the forward definition.
        If not provided the network_module is used.
    :param forward_step_name: path to the search decoder file containing forward_step and hooks
    :param forward_init_args: additional arguments to pass to forward_init
    :param unhashed_forward_init_args: additional non-hashed arguments to pass to forward_init
    :param include_native_ops: include the i6_native_ops for e.g. Fast-Baum-Welch or Warp-RNNT
    :param debug: run training in debug mode: linking from recipe instead of copy
    :return:
    """

    package = PACKAGE + ".pytorch_networks"

    # if unhashed_net_args is not None and unhashed_net_args.pop("run_new_mem", False):
    #     from i6_core.tools.git import CloneGitRepositoryJob
    #     TORCH_MEMRISTOR_PATH = CloneGitRepositoryJob(
    #         url="https://github.com/rwth-i6/SynaptogenML",
    #         commit="163328b6b957c3ef37d1be0b3f5d9a7161e3f409",
    #         checkout_folder_name="SynaptogenML",
    #     ).out_repository.copy()
    #     TORCH_MEMRISTOR_PATH = TORCH_MEMRISTOR_PATH + "/.."
    # else:
    #     from .default_tools import TORCH_MEMRISTOR_PATH

    pytorch_model_import = PartialImport(
        code_object_path=package + ".%s.Model" % network_module,
        unhashed_package_root=PACKAGE,
        hashed_arguments=net_args,
        unhashed_arguments=unhashed_net_args or {},
        import_as="get_model",
    )

    i6_models = ExternalImport(import_path=I6_MODELS_REPO_PATH)

    serializer_objects = [
        i6_models,
        pytorch_model_import,
    ]

    if import_memristor is True:
        # print(TORCH_MEMRISTOR_PATH)
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH)
        serializer_objects.insert(1, memristor_modules)
    elif import_memristor == "new":
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH_v2)
        serializer_objects.insert(1, memristor_modules)
    elif import_memristor == "new_v3":
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH_v3)
        serializer_objects.insert(1, memristor_modules)
    elif import_memristor == "new_v4":
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH_v4)
        serializer_objects.insert(1, memristor_modules)
    elif import_memristor == "new_v5":
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH_v5)
        serializer_objects.insert(1, memristor_modules)
    elif import_memristor == "new_v6":
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH_v6)
        serializer_objects.insert(1, memristor_modules)
    elif import_memristor == "new_v7":
        assert TORCH_MEMRISTOR_PATH_v7 is not None, "fill TORCH_MEMRISTOR_PATH_v7_COMMIT in default_tools.py"
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH_v7)
        serializer_objects.insert(1, memristor_modules)
    elif import_memristor == "new_v8":
        assert TORCH_MEMRISTOR_PATH_v8 is not None, "fill TORCH_MEMRISTOR_PATH_v8_COMMIT in default_tools.py"
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH_v8)
        serializer_objects.insert(1, memristor_modules)
    elif import_memristor == "new_v9":
        assert TORCH_MEMRISTOR_PATH_v9 is not None, "fill TORCH_MEMRISTOR_PATH_v9_COMMIT in default_tools.py"
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH_v9)
        serializer_objects.insert(1, memristor_modules)
    elif import_memristor == "new_v10":
        assert TORCH_MEMRISTOR_PATH_v10 is not None, "fill TORCH_MEMRISTOR_PATH_v10_COMMIT in default_tools.py"
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH_v10)
        serializer_objects.insert(1, memristor_modules)
    elif import_memristor == "energy":
        memristor_modules = ExternalImport(import_path=TORCH_MEMRISTOR_PATH_ENERGY)
        serializer_objects.insert(1, memristor_modules)

    if include_native_ops:
        i6_native_ops = ExternalImport(import_path=I6_NATIVE_OPS_REPO_PATH)
        # has to be in the beginning
        serializer_objects.insert(0, i6_native_ops)

    if run_rasr is True:
        i6_core_module = ExternalImport(import_path=I6_CORE_REPO_PATH + '/..')
        serializer_objects.append(i6_core_module)
        rasr_module = ExternalImport(import_path=rasr_binary_path)
        serializer_objects.append(rasr_module)

    forward_module = forward_module or network_module

    forward_step = Import(
        code_object_path=package + ".%s.%s_step" % (forward_module, forward_step_name),
        unhashed_package_root=PACKAGE,
        import_as="forward_step",
    )
    init_hook = PartialImport(
        code_object_path=package + ".%s.%s_init_hook" % (forward_module, forward_step_name),
        unhashed_package_root=PACKAGE,
        hashed_arguments=forward_init_args or {},
        unhashed_arguments=unhashed_forward_init_args or {},
        import_as="forward_init_hook",
    )
    finish_hook = Import(
        code_object_path=package + ".%s.%s_finish_hook" % (forward_module, forward_step_name),
        unhashed_package_root=PACKAGE,
        import_as="forward_finish_hook",
    )
    serializer_objects.extend([forward_step, init_hook, finish_hook])

    serializer = Collection(
        serializer_objects=serializer_objects,
        make_local_package_copy=not debug,
        packages={
            package,
        },
    )
    return serializer
