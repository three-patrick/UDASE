"""!
@brief Argument parser for all experiments.

"""

import argparse


def tuple_availavle_speech(s):
    try:
        x, y = map(float, s.split(","))
        return (x, y)
    except Exception as e:
        print(e)
        raise argparse.ArgumentTypeError("Tuples must be in the form x,y")


def get_args():
    """! Command line parser"""
    parser = argparse.ArgumentParser(description="Experiment Argument Parser")
    # ===============================================
    parser.add_argument(
        "--warmup_checkpoint",
        type=str,
        help="""The absolute path of a pre-trained separation model
        that will be used for warm start for the teacher network.""",
        default="./pretrained_model/supervised_model.pt.tar",
    )
    parser.add_argument(
        "--checkpoint_storage_path",
        type=str,
        help="""The absolute path for storing the model checkpoints.""",
        default="./checkpoint",
    )
    parser.add_argument(
        "-bs",
        "--batch_size",
        type=int,
        help="""The number of samples in each batch.
                Warning: Cannot be less than the number of
                the validation samples""",
        # default=4,
        default=8,
    )
    # Datasets arguments
    parser.add_argument(
        "--train",
        type=str,
        help="Path to train SCP",
        default=""
    )
    
    parser.add_argument(
        "--val",
        type=str,
        help="Path to val SCP",
        default=""
    )
    
    parser.add_argument(
        "--test",
        type=str,
        help="Path to test SCP",
        default=None
    )

    # Device params
    parser.add_argument(
        "-cad",
        "--cuda_available_devices",
        type=str,
        nargs="+",
        help="""A list of Cuda IDs that would be
                            available for running this experiment""",
        # default=["0,1,2,3"],
        default=["0,1"],
        choices=["0", "1", "2", "3", "4", "5", "6", "7"],
    )
    # 12
    parser.add_argument(
        "--n_jobs",
        type=int,
        help="""The number of cpu workers for loading the data, etc.""",
        # default=4,
        default=12,
    )
    # 
    parser.add_argument(
        "--audio_timelength",
        type=float,
        help="""The timelength of the audio that you want
                                to load in seconds.""",
        default=4.0,
    )
    parser.add_argument(
        "-fs", type=int, help="""Sampling rate of the audio.""", default=16000
    )

    # 
    parser.add_argument(
        "--initialize_student_from_checkpoint",
        action='store_true',
        help="""When set RemixIT's student will get initialized from the same
            checkpoint as the student. Needs to be used with momentum.""",
        default=True,
        # default=False,
    )

    # 0.99
    parser.add_argument(
        "--teacher_momentum",
        type=float,
        help=""" If this is set to higher than 0, that means that RemixIT's
        student needs to be the same as the teacher and get initialized from the same
        checkpoint. A good value would be somewhere near the region of [0.9-0.99].
        The momentum of the teacher weight model updates
        in the update of the form t_w = momentum * t_w + (1 - momentum) * s_w.""",
        # default=0.,
        default=0.99,
    )

    # 1
    parser.add_argument(
        "--n_epochs_teacher_update",
        type=int,
        help="""The number of epochs that the teacher model is going to get updated
        using the weights from the student model.""",
        default=1,
        # default=None,
    )
    parser.add_argument(
        "--rescale_to_input_mixture",
        action='store_true',
        help="""Rescale the output estimates using the mean and the std of the input mixture.""",
        default=False,
    )
    
    # 100
    parser.add_argument(
        "--n_epochs",
        type=int,
        help="""The number of epochs that the model will be trained for.""",
        # default=80,
        default=100,
    )
    #
    parser.add_argument(
        "-lr",
        "--learning_rate",
        type=float,
        help="""Initial Learning rate""",
        default=1e-3,
    )
    # 3.
    parser.add_argument(
        "--divide_lr_by",
        type=float,
        help="""The factor that the learning rate
                            would be divided by""",
        # default=2.0,
        default=3.0,
    )
    # 10
    parser.add_argument(
        "--patience",
        type=int,
        help="""Patience until reducing the learning rate .""",
        default=10,
    )
    #
    parser.add_argument(
        "--optimizer",
        type=str,
        help="""The optimizer that you want to use""",
        default="adam",
        choices=["adam"],
    )
    # 5.0
    parser.add_argument(
        "--clip_grad_norm",
        type=float,
        help="""The norm value which all gradients
        are going to be clipped, 0 means that no
        grads are going to be clipped""",
        default=5.0,
    )
    #
    parser.add_argument(
        "--max_abs_snr",
        type=float,
        help="""The maximum absolute value of the SNR of
                                the mixtures.""",
        default=5.0,
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        help="""Name of current experiment""",
        default=None,
    )
    parser.add_argument(
        "--project_name",
        type=str,
        help="""Name of current experiment""",
        # default="yolo_experiment"
        default="",
        )
    parser.add_argument(
        "--save_models_every",
        type=int,
        help="""Save models every how many epochs.""",
        # default=0,
        default=1,
    )
    parser.add_argument(
        "--full_eval_every",
        type=int,
        help="""The number of epochs per which STOI and PESQ are also going to be
        evaluated. Be aware that those metrics need to be computed on CPU and are
        going to be time consuming.""",
        default=5,
    )
    parser.add_argument(
        "--n_fft",
        type=int,
        help="",
        default=512,
    )
    parser.add_argument(
        "--hop_size",
        type=int,
        help="",
        default=128,
    )

    return parser.parse_args()
