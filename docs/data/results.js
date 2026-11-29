window.BAT_RESULTS = {
  "generated_at": "2026-11-29T05:41:41Z",
  "environment": {
    "python": "3.12.3",
    "torch": "2.15.0+cpu",
    "numpy": "2.5.5",
    "platform": "Linux-7.0.0-38-generic-x86_64-with-glibc2.39"
  },
  "models": [
    {
      "id": "mlp_random",
      "label": "MLP, default initialisation",
      "description": "256-512-512-256 with LayerNorm, parameters drawn from PyTorch's default initialisation. Near worst case for an entropy coder: the weights are close to uniform, so the ternary symbol distribution is not very skewed.",
      "params": 526080,
      "fp32_bytes": 2104320
    },
    {
      "id": "mlp_trained",
      "label": "MLP, trained (distillation)",
      "description": "16-256-256-16 MLP trained for 600 Adam steps to imitate a random teacher on 256 synthetic inputs. A stand-in for a trained network, not a benchmark task; final MSE 0.00000.",
      "params": 74256,
      "fp32_bytes": 297024,
      "steps": 600,
      "final_mse": 1.3705442825084901e-07
    }
  ],
  "runs": [
    {
      "mode": "ternary",
      "config": {
        "mode": "ternary",
        "threshold": 0.0,
        "prune_ratio": 0.0
      },
      "label": "ternary t=0",
      "archive_bytes": 83065,
      "fp32_bytes": 2104320,
      "ratio": 25.333413591765485,
      "bits_per_weight": 1.263153892944039,
      "sparsity": 0.0,
      "encoded_params": 524288,
      "total_params": 526080,
      "cosine": 0.8663156852213506,
      "rmse": 0.014247596249745555,
      "cosine_including_raw": 0.9188872935390858,
      "rmse_including_raw": 0.014223309374896569,
      "encoded_numel": 524288,
      "max_abs_error": 0.03502127155661583,
      "encode_seconds": 0.024504033999846797,
      "decode_seconds": 0.25274096700013615,
      "weights_per_second": 2081498.7227603532,
      "bit_budget": {
        "codes": 524288,
        "scales": 40960,
        "codebooks": 0,
        "code_length_tables": 72,
        "raw_tensors": 57344,
        "container": 41856,
        "total": 664520
      },
      "huffman": {
        "layers": [
          {
            "name": "layers.0.weight",
            "symbols": 131072,
            "entropy_bits": 0.9999882055521785,
            "lower_bound_bits": 131070.45407813514,
            "upper_bound_bits": 262142.45407813514,
            "achieved_bits": 131072.0,
            "achieved_bits_per_symbol": 1.0,
            "gap_to_entropy_percent": 0.0011794586932234452,
            "alphabet": 3
          },
          {
            "name": "layers.2.weight",
            "symbols": 262144,
            "entropy_bits": 0.9999975410161897,
            "lower_bound_bits": 262143.35539214802,
            "upper_bound_bits": 524287.355392148,
            "achieved_bits": 262144.0,
            "achieved_bits_per_symbol": 1.0,
            "gap_to_entropy_percent": 0.0002458989857068161,
            "alphabet": 3
          },
          {
            "name": "layers.4.weight",
            "symbols": 131072,
            "entropy_bits": 0.9999909601430329,
            "lower_bound_bits": 131070.81512786761,
            "upper_bound_bits": 262142.81512786762,
            "achieved_bits": 131072.0,
            "achieved_bits_per_symbol": 1.0,
            "gap_to_entropy_percent": 0.0009039938686949966,
            "alphabet": 3
          }
        ],
        "code_length_histogram": {
          "1": 6
        },
        "total_symbols": 524288,
        "total_achieved_bits": 524288.0,
        "total_entropy_lower_bits": 524284.6245981508,
        "overhead_over_entropy_percent": 0.0006438109551254456
      },
      "analytic": {
        "predicted_rmse": 0.014247596249745555,
        "least_squares_rmse": 0.014247596249745514,
        "numel": 524288,
        "layers": [
          {
            "name": "layers.0.weight",
            "rmse_stored": 0.018025181017911885,
            "rmse_least_squares": 0.018025181017911843,
            "improvement_percent": 2.3314683517128287e-13
          },
          {
            "name": "layers.2.weight",
            "rmse_stored": 0.012749824002555192,
            "rmse_least_squares": 0.01274982400255515,
            "improvement_percent": 3.219646771412954e-13
          },
          {
            "name": "layers.4.weight",
            "rmse_stored": 0.012726068546974688,
            "rmse_least_squares": 0.012726068546974646,
            "improvement_percent": 3.219646771412954e-13
          }
        ]
      },
      "analytic_relative_gap": 0.0,
      "layers": [
        {
          "name": "layers.0.weight",
          "kind": "ternary",
          "shape": [
            512,
            256
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.8660183289060088,
          "rmse": 0.018025181017911885,
          "bits": 147480,
          "bits_per_weight": 1.12518310546875,
          "sparsity": 0.0
        },
        {
          "name": "layers.0.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 0.9999999999999999,
          "rmse": 0.0
        },
        {
          "name": "layers.2.weight",
          "kind": "ternary",
          "shape": [
            512,
            512
          ],
          "numel": 262144,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.8662874036235345,
          "rmse": 0.012749824002555192,
          "bits": 278552,
          "bits_per_weight": 1.062591552734375,
          "sparsity": 0.0
        },
        {
          "name": "layers.2.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "layers.4.weight",
          "kind": "ternary",
          "shape": [
            256,
            512
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.8669644862663537,
          "rmse": 0.012726068546974688,
          "bits": 139288,
          "bits_per_weight": 1.06268310546875,
          "sparsity": 0.0
        },
        {
          "name": "layers.4.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.weight",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_random"
    },
    {
      "mode": "ternary",
      "config": {
        "mode": "ternary",
        "threshold": 0.05,
        "prune_ratio": 0.0
      },
      "label": "ternary t=0.05",
      "archive_bytes": 117561,
      "fp32_bytes": 2104320,
      "ratio": 17.899813713731593,
      "bits_per_weight": 1.787728102189781,
      "sparsity": 0.05483055114746094,
      "encoded_params": 524288,
      "total_params": 526080,
      "cosine": 0.8885119819146687,
      "rmse": 0.013154993063776219,
      "cosine_including_raw": 0.9316859026843344,
      "rmse_including_raw": 0.013132568575316108,
      "encoded_numel": 524288,
      "max_abs_error": 0.03464896231889725,
      "encode_seconds": 0.03277538799989088,
      "decode_seconds": 0.2127690419999908,
      "weights_per_second": 2472540.15459647,
      "bit_budget": {
        "codes": 800192,
        "scales": 40960,
        "codebooks": 0,
        "code_length_tables": 72,
        "raw_tensors": 57344,
        "container": 41920,
        "total": 940488
      },
      "huffman": {
        "layers": [
          {
            "name": "layers.0.weight",
            "symbols": 131072,
            "entropy_bits": 1.2587997597203837,
            "lower_bound_bits": 164993.40210607013,
            "upper_bound_bits": 296065.40210607013,
            "achieved_bits": 200092.0,
            "achieved_bits_per_symbol": 1.526580810546875,
            "gap_to_entropy_percent": 21.272728149072194,
            "alphabet": 3
          },
          {
            "name": "layers.2.weight",
            "symbols": 262144,
            "entropy_bits": 1.2512963609614087,
            "lower_bound_bits": 328019.83324786753,
            "upper_bound_bits": 590163.8332478675,
            "achieved_bits": 400233.0,
            "achieved_bits_per_symbol": 1.5267677307128906,
            "gap_to_entropy_percent": 22.014878197186547,
            "alphabet": 3
          },
          {
            "name": "layers.4.weight",
            "symbols": 131072,
            "entropy_bits": 1.2454239700819199,
            "lower_bound_bits": 163240.2106065774,
            "upper_bound_bits": 294312.2106065774,
            "achieved_bits": 199856.0,
            "achieved_bits_per_symbol": 1.5247802734375,
            "gap_to_entropy_percent": 22.43061881466799,
            "alphabet": 3
          }
        ],
        "code_length_histogram": {
          "1": 3,
          "2": 6
        },
        "total_symbols": 524288,
        "total_achieved_bits": 800181.0,
        "total_entropy_lower_bits": 656253.4459605151,
        "overhead_over_entropy_percent": 21.931702595302593
      },
      "analytic": {
        "predicted_rmse": 0.013154993063776219,
        "least_squares_rmse": 0.013084942050043905,
        "numel": 524288,
        "layers": [
          {
            "name": "layers.0.weight",
            "rmse_stored": 0.016606155492577452,
            "rmse_least_squares": 0.01651059087417179,
            "improvement_percent": 0.5754770780532437
          },
          {
            "name": "layers.2.weight",
            "rmse_stored": 0.011779813790624458,
            "rmse_least_squares": 0.01171906062143883,
            "improvement_percent": 0.5157396395686686
          },
          {
            "name": "layers.4.weight",
            "rmse_stored": 0.011786557763179594,
            "rmse_least_squares": 0.011729895954347912,
            "improvement_percent": 0.4807324578571137
          }
        ]
      },
      "analytic_relative_gap": 0.0,
      "layers": [
        {
          "name": "layers.0.weight",
          "kind": "ternary",
          "shape": [
            512,
            256
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.888868092284401,
          "rmse": 0.016606155492577452,
          "bits": 216504,
          "bits_per_weight": 1.65179443359375,
          "sparsity": 0.05712890625
        },
        {
          "name": "layers.0.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 0.9999999999999999,
          "rmse": 0.0
        },
        {
          "name": "layers.2.weight",
          "kind": "ternary",
          "shape": [
            512,
            512
          ],
          "numel": 262144,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.8883108295981355,
          "rmse": 0.011779813790624458,
          "bits": 416648,
          "bits_per_weight": 1.589385986328125,
          "sparsity": 0.0546875
        },
        {
          "name": "layers.2.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "layers.4.weight",
          "kind": "ternary",
          "shape": [
            256,
            512
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.8882089935328737,
          "rmse": 0.011786557763179594,
          "bits": 208072,
          "bits_per_weight": 1.58746337890625,
          "sparsity": 0.05281829833984375
        },
        {
          "name": "layers.4.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.weight",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_random"
    },
    {
      "mode": "ternary",
      "config": {
        "mode": "ternary",
        "threshold": 0.1,
        "prune_ratio": 0.0
      },
      "label": "ternary t=0.1",
      "archive_bytes": 119353,
      "fp32_bytes": 2104320,
      "ratio": 17.631060802828586,
      "bits_per_weight": 1.8149787104622872,
      "sparsity": 0.10838699340820312,
      "encoded_params": 524288,
      "total_params": 526080,
      "cosine": 0.9068231310859654,
      "rmse": 0.01228833020970366,
      "cosine_including_raw": 0.9417152766023842,
      "rmse_including_raw": 0.012267383047032758,
      "encoded_numel": 524288,
      "max_abs_error": 0.03464896231889725,
      "encode_seconds": 0.03487288099995567,
      "decode_seconds": 0.20692709900004047,
      "weights_per_second": 2542344.635102129,
      "bit_budget": {
        "codes": 814168,
        "scales": 40960,
        "codebooks": 0,
        "code_length_tables": 72,
        "raw_tensors": 57344,
        "container": 42280,
        "total": 954824
      },
      "huffman": {
        "layers": [
          {
            "name": "layers.0.weight",
            "symbols": 131072,
            "entropy_bits": 1.3949492193414956,
            "lower_bound_bits": 182838.78407752851,
            "upper_bound_bits": 313910.7840775285,
            "achieved_bits": 203597.0,
            "achieved_bits_per_symbol": 1.5533218383789062,
            "gap_to_entropy_percent": 11.353289198023454,
            "alphabet": 3
          },
          {
            "name": "layers.2.weight",
            "symbols": 262144,
            "entropy_bits": 1.385379979346126,
            "lower_bound_bits": 363169.0493057108,
            "upper_bound_bits": 625313.0493057108,
            "achieved_bits": 407216.0,
            "achieved_bits_per_symbol": 1.55340576171875,
            "gap_to_entropy_percent": 12.128497948406135,
            "alphabet": 3
          },
          {
            "name": "layers.4.weight",
            "symbols": 131072,
            "entropy_bits": 1.3806366295983326,
            "lower_bound_bits": 180962.80431471264,
            "upper_bound_bits": 312034.80431471264,
            "achieved_bits": 203346.0,
            "achieved_bits_per_symbol": 1.5514068603515625,
            "gap_to_entropy_percent": 12.368948287494884,
            "alphabet": 3
          }
        ],
        "code_length_histogram": {
          "1": 3,
          "2": 6
        },
        "total_symbols": 524288,
        "total_achieved_bits": 814159.0,
        "total_entropy_lower_bits": 726970.637697952,
        "overhead_over_entropy_percent": 11.99338154538696
      },
      "analytic": {
        "predicted_rmse": 0.01228833020970366,
        "least_squares_rmse": 0.01201631957446147,
        "numel": 524288,
        "layers": [
          {
            "name": "layers.0.weight",
            "rmse_stored": 0.015493007065757897,
            "rmse_least_squares": 0.01512628456684849,
            "improvement_percent": 2.3670195033985597
          },
          {
            "name": "layers.2.weight",
            "rmse_stored": 0.011012020797990522,
            "rmse_least_squares": 0.010775873949360451,
            "improvement_percent": 2.144446082713203
          },
          {
            "name": "layers.4.weight",
            "rmse_stored": 0.011020424915604968,
            "rmse_least_squares": 0.010794644084917962,
            "improvement_percent": 2.04874886781633
          }
        ]
      },
      "analytic_relative_gap": 0.0,
      "layers": [
        {
          "name": "layers.0.weight",
          "kind": "ternary",
          "shape": [
            512,
            256
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9075600980305419,
          "rmse": 0.015493007065757897,
          "bits": 220008,
          "bits_per_weight": 1.67852783203125,
          "sparsity": 0.1125335693359375
        },
        {
          "name": "layers.0.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 0.9999999999999999,
          "rmse": 0.0
        },
        {
          "name": "layers.2.weight",
          "kind": "ternary",
          "shape": [
            512,
            512
          ],
          "numel": 262144,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9064196747249078,
          "rmse": 0.011012020797990522,
          "bits": 423624,
          "bits_per_weight": 1.615997314453125,
          "sparsity": 0.10776901245117188
        },
        {
          "name": "layers.2.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "layers.4.weight",
          "kind": "ternary",
          "shape": [
            256,
            512
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9061739623683953,
          "rmse": 0.011020424915604968,
          "bits": 211568,
          "bits_per_weight": 1.6141357421875,
          "sparsity": 0.10547637939453125
        },
        {
          "name": "layers.4.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.weight",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_random"
    },
    {
      "mode": "ternary",
      "config": {
        "mode": "ternary",
        "threshold": 0.2,
        "prune_ratio": 0.0
      },
      "label": "ternary t=0.2",
      "archive_bytes": 123001,
      "fp32_bytes": 2104320,
      "ratio": 17.108153592247216,
      "bits_per_weight": 1.8704531630170316,
      "sparsity": 0.21688461303710938,
      "encoded_params": 524288,
      "total_params": 526080,
      "cosine": 0.9328320868993067,
      "rmse": 0.011323590013702834,
      "cosine_including_raw": 0.9540646178814656,
      "rmse_including_raw": 0.011304287442384847,
      "encoded_numel": 524288,
      "max_abs_error": 0.03464896231889725,
      "encode_seconds": 0.01865215500015438,
      "decode_seconds": 0.1599204760000248,
      "weights_per_second": 3289635.0308506987,
      "bit_budget": {
        "codes": 842952,
        "scales": 40960,
        "codebooks": 0,
        "code_length_tables": 72,
        "raw_tensors": 57344,
        "container": 42680,
        "total": 984008
      },
      "huffman": {
        "layers": [
          {
            "name": "layers.0.weight",
            "symbols": 131072,
            "entropy_bits": 1.5437902229200804,
            "lower_bound_bits": 202347.67209858078,
            "upper_bound_bits": 333419.67209858075,
            "achieved_bits": 211091.0,
            "achieved_bits_per_symbol": 1.6104965209960938,
            "gap_to_entropy_percent": 4.320943162202329,
            "alphabet": 3
          },
          {
            "name": "layers.2.weight",
            "symbols": 262144,
            "entropy_bits": 1.5361471206524917,
            "lower_bound_bits": 402691.7507963268,
            "upper_bound_bits": 664835.7507963268,
            "achieved_bits": 421401.0,
            "achieved_bits_per_symbol": 1.6075172424316406,
            "gap_to_entropy_percent": 4.646047297138689,
            "alphabet": 3
          },
          {
            "name": "layers.4.weight",
            "symbols": 131072,
            "entropy_bits": 1.5337676305460803,
            "lower_bound_bits": 201033.99087093584,
            "upper_bound_bits": 332105.99087093584,
            "achieved_bits": 210441.0,
            "achieved_bits_per_symbol": 1.6055374145507812,
            "gap_to_entropy_percent": 4.679312731299978,
            "alphabet": 3
          }
        ],
        "code_length_histogram": {
          "1": 3,
          "2": 6
        },
        "total_symbols": 524288,
        "total_achieved_bits": 842933.0,
        "total_entropy_lower_bits": 806073.4137658434,
        "overhead_over_entropy_percent": 4.57273315366582
      },
      "analytic": {
        "predicted_rmse": 0.011323590013702834,
        "least_squares_rmse": 0.010264214494550597,
        "numel": 524288,
        "layers": [
          {
            "name": "layers.0.weight",
            "rmse_stored": 0.014304431529223772,
            "rmse_least_squares": 0.01289199267683557,
            "improvement_percent": 9.87413480572512
          },
          {
            "name": "layers.2.weight",
            "rmse_stored": 0.010135726151993438,
            "rmse_least_squares": 0.009213162753000069,
            "improvement_percent": 9.102094760244928
          },
          {
            "name": "layers.4.weight",
            "rmse_stored": 0.010139630790273559,
            "rmse_least_squares": 0.009243818786327037,
            "improvement_percent": 8.834759593079355
          }
        ]
      },
      "analytic_relative_gap": 0.0,
      "layers": [
        {
          "name": "layers.0.weight",
          "kind": "ternary",
          "shape": [
            512,
            256
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9336121103603542,
          "rmse": 0.014304431529223772,
          "bits": 227504,
          "bits_per_weight": 1.7357177734375,
          "sparsity": 0.2245025634765625
        },
        {
          "name": "layers.0.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 0.9999999999999999,
          "rmse": 0.0
        },
        {
          "name": "layers.2.weight",
          "kind": "ternary",
          "shape": [
            512,
            512
          ],
          "numel": 262144,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9324611906859784,
          "rmse": 0.010135726151993438,
          "bits": 437816,
          "bits_per_weight": 1.670135498046875,
          "sparsity": 0.21524810791015625
        },
        {
          "name": "layers.2.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "layers.4.weight",
          "kind": "ternary",
          "shape": [
            256,
            512
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9320569679205677,
          "rmse": 0.010139630790273559,
          "bits": 218664,
          "bits_per_weight": 1.66827392578125,
          "sparsity": 0.2125396728515625
        },
        {
          "name": "layers.4.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.weight",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_random"
    },
    {
      "mode": "ternary",
      "config": {
        "mode": "ternary",
        "threshold": 0.3,
        "prune_ratio": 0.0
      },
      "label": "ternary t=0.3",
      "archive_bytes": 126393,
      "fp32_bytes": 2104320,
      "ratio": 16.649023284517337,
      "bits_per_weight": 1.9220346715328467,
      "sparsity": 0.3260974884033203,
      "encoded_params": 524288,
      "total_params": 526080,
      "cosine": 0.9426274588646415,
      "rmse": 0.011601073559236133,
      "cosine_including_raw": 0.9550675734084224,
      "rmse_including_raw": 0.011581298147173413,
      "encoded_numel": 524288,
      "max_abs_error": 0.03464896231889725,
      "encode_seconds": 0.023136648999980025,
      "decode_seconds": 0.17400714900009007,
      "weights_per_second": 3023324.058942703,
      "bit_budget": {
        "codes": 870984,
        "scales": 40960,
        "codebooks": 0,
        "code_length_tables": 72,
        "raw_tensors": 57344,
        "container": 41784,
        "total": 1011144
      },
      "huffman": {
        "layers": [
          {
            "name": "layers.0.weight",
            "symbols": 131072,
            "entropy_bits": 1.5849114002381177,
            "lower_bound_bits": 207737.50705201057,
            "upper_bound_bits": 338809.50705201057,
            "achieved_bits": 217965.0,
            "achieved_bits_per_symbol": 1.6629409790039062,
            "gap_to_entropy_percent": 4.92327702066282,
            "alphabet": 3
          },
          {
            "name": "layers.2.weight",
            "symbols": 262144,
            "entropy_bits": 1.5846215624314666,
            "lower_bound_bits": 415399.0348620344,
            "upper_bound_bits": 677543.0348620344,
            "achieved_bits": 435453.0,
            "achieved_bits_per_symbol": 1.6611213684082031,
            "gap_to_entropy_percent": 4.827638837588077,
            "alphabet": 3
          },
          {
            "name": "layers.4.weight",
            "symbols": 131072,
            "entropy_bits": 1.5844701370032355,
            "lower_bound_bits": 207679.66979728808,
            "upper_bound_bits": 338751.6697972881,
            "achieved_bits": 217557.0,
            "achieved_bits_per_symbol": 1.6598281860351562,
            "gap_to_entropy_percent": 4.756040980011655,
            "alphabet": 3
          }
        ],
        "code_length_histogram": {
          "1": 3,
          "2": 6
        },
        "total_symbols": 524288,
        "total_achieved_bits": 870975.0,
        "total_entropy_lower_bits": 830816.2117113329,
        "overhead_over_entropy_percent": 4.833654871267767
      },
      "analytic": {
        "predicted_rmse": 0.011601073559236133,
        "least_squares_rmse": 0.009505941772258646,
        "numel": 524288,
        "layers": [
          {
            "name": "layers.0.weight",
            "rmse_stored": 0.014771043973003873,
            "rmse_least_squares": 0.01202422345413808,
            "improvement_percent": 18.595980919737208
          },
          {
            "name": "layers.2.weight",
            "rmse_stored": 0.0103329481864061,
            "rmse_least_squares": 0.008494960199970831,
            "improvement_percent": 17.787643499977136
          },
          {
            "name": "layers.4.weight",
            "rmse_stored": 0.010325514728521314,
            "rmse_least_squares": 0.008517104474941367,
            "improvement_percent": 17.513996165098924
          }
        ]
      },
      "analytic_relative_gap": 0.0,
      "layers": [
        {
          "name": "layers.0.weight",
          "kind": "ternary",
          "shape": [
            512,
            256
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9424531036821365,
          "rmse": 0.014771043973003873,
          "bits": 234376,
          "bits_per_weight": 1.78814697265625,
          "sparsity": 0.33705902099609375
        },
        {
          "name": "layers.0.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 0.9999999999999999,
          "rmse": 0.0
        },
        {
          "name": "layers.2.weight",
          "kind": "ternary",
          "shape": [
            512,
            512
          ],
          "numel": 262144,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9428600393675315,
          "rmse": 0.0103329481864061,
          "bits": 451864,
          "bits_per_weight": 1.723724365234375,
          "sparsity": 0.3231239318847656
        },
        {
          "name": "layers.2.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "layers.4.weight",
          "kind": "ternary",
          "shape": [
            256,
            512
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9425779368629974,
          "rmse": 0.010325514728521314,
          "bits": 225776,
          "bits_per_weight": 1.7225341796875,
          "sparsity": 0.32108306884765625
        },
        {
          "name": "layers.4.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.weight",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_random"
    },
    {
      "mode": "ternary",
      "config": {
        "mode": "ternary",
        "threshold": 0.5,
        "prune_ratio": 0.0
      },
      "label": "ternary t=0.5",
      "archive_bytes": 113017,
      "fp32_bytes": 2104320,
      "ratio": 18.61949972128087,
      "bits_per_weight": 1.7186283454987834,
      "sparsity": 0.5434074401855469,
      "encoded_params": 524288,
      "total_params": 526080,
      "cosine": 0.9011756443446155,
      "rmse": 0.015333328447573681,
      "cosine_including_raw": 0.917870595888235,
      "rmse_including_raw": 0.015307190901575818,
      "encoded_numel": 524288,
      "max_abs_error": 0.03931383043527603,
      "encode_seconds": 0.020544645999962086,
      "decode_seconds": 0.16096426600006453,
      "weights_per_second": 3268303.0406251107,
      "bit_budget": {
        "codes": 763680,
        "scales": 40960,
        "codebooks": 0,
        "code_length_tables": 72,
        "raw_tensors": 57344,
        "container": 42080,
        "total": 904136
      },
      "huffman": {
        "layers": [
          {
            "name": "layers.0.weight",
            "symbols": 131072,
            "entropy_bits": 1.4268403091017263,
            "lower_bound_bits": 187018.81299458147,
            "upper_bound_bits": 318090.8129945815,
            "achieved_bits": 188478.0,
            "achieved_bits_per_symbol": 1.4379730224609375,
            "gap_to_entropy_percent": 0.7802354116432042,
            "alphabet": 3
          },
          {
            "name": "layers.2.weight",
            "symbols": 262144,
            "entropy_bits": 1.4580543917187303,
            "lower_bound_bits": 382220.21046271484,
            "upper_bound_bits": 644364.2104627148,
            "achieved_bits": 383303.0,
            "achieved_bits_per_symbol": 1.4621849060058594,
            "gap_to_entropy_percent": 0.2832894513804751,
            "alphabet": 3
          },
          {
            "name": "layers.4.weight",
            "symbols": 131072,
            "entropy_bits": 1.460289893621295,
            "lower_bound_bits": 191403.11693673037,
            "upper_bound_bits": 322475.11693673034,
            "achieved_bits": 191893.0,
            "achieved_bits_per_symbol": 1.4640274047851562,
            "gap_to_entropy_percent": 0.2559430959693243,
            "alphabet": 3
          }
        ],
        "code_length_histogram": {
          "1": 3,
          "2": 6
        },
        "total_symbols": 524288,
        "total_achieved_bits": 763674.0,
        "total_entropy_lower_bits": 760642.1403940266,
        "overhead_over_entropy_percent": 0.3985921164455508
      },
      "analytic": {
        "predicted_rmse": 0.015333328447573681,
        "least_squares_rmse": 0.012351752429567632,
        "numel": 524288,
        "layers": [
          {
            "name": "layers.0.weight",
            "rmse_stored": 0.019822043813341742,
            "rmse_least_squares": 0.016060760933495486,
            "improvement_percent": 18.975252578720603
          },
          {
            "name": "layers.2.weight",
            "rmse_stored": 0.013517410872914033,
            "rmse_least_squares": 0.010838781520349878,
            "improvement_percent": 19.816142142513026
          },
          {
            "name": "layers.4.weight",
            "rmse_stored": 0.013494059091774448,
            "rmse_least_squares": 0.010833131628050538,
            "improvement_percent": 19.719251602699206
          }
        ]
      },
      "analytic_relative_gap": 0.0,
      "layers": [
        {
          "name": "layers.0.weight",
          "kind": "ternary",
          "shape": [
            512,
            256
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.8950090043499045,
          "rmse": 0.019822043813341742,
          "bits": 204888,
          "bits_per_weight": 1.56317138671875,
          "sparsity": 0.5620269775390625
        },
        {
          "name": "layers.0.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 0.9999999999999999,
          "rmse": 0.0
        },
        {
          "name": "layers.2.weight",
          "kind": "ternary",
          "shape": [
            512,
            512
          ],
          "numel": 262144,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9052403969641251,
          "rmse": 0.013517410872914033,
          "bits": 399712,
          "bits_per_weight": 1.5247802734375,
          "sparsity": 0.5378150939941406
        },
        {
          "name": "layers.2.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "layers.4.weight",
          "kind": "ternary",
          "shape": [
            256,
            512
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9054189071407608,
          "rmse": 0.013494059091774448,
          "bits": 200112,
          "bits_per_weight": 1.5267333984375,
          "sparsity": 0.5359725952148438
        },
        {
          "name": "layers.4.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.weight",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_random"
    },
    {
      "mode": "ternary",
      "config": {
        "mode": "ternary",
        "threshold": 0.7,
        "prune_ratio": 0.0
      },
      "label": "ternary t=0.7",
      "archive_bytes": 98617,
      "fp32_bytes": 2104320,
      "ratio": 21.338308810854112,
      "bits_per_weight": 1.4996502433090024,
      "sparsity": 0.7626228332519531,
      "encoded_params": 524288,
      "total_params": 526080,
      "cosine": 0.7368825358251788,
      "rmse": 0.02132804287263608,
      "cosine_including_raw": 0.8157789046374919,
      "rmse_including_raw": 0.021291686227413776,
      "encoded_numel": 524288,
      "max_abs_error": 0.05514178425073624,
      "encode_seconds": 0.023978145999990375,
      "decode_seconds": 0.1708176409999851,
      "weights_per_second": 3079775.5836005597,
      "bit_budget": {
        "codes": 648752,
        "scales": 40960,
        "codebooks": 0,
        "code_length_tables": 72,
        "raw_tensors": 57344,
        "container": 41808,
        "total": 788936
      },
      "huffman": {
        "layers": [
          {
            "name": "layers.0.weight",
            "symbols": 131072,
            "entropy_bits": 0.9604993419020695,
            "lower_bound_bits": 125894.56974178806,
            "upper_bound_bits": 256966.56974178806,
            "achieved_bits": 159005.0,
            "achieved_bits_per_symbol": 1.2131118774414062,
            "gap_to_entropy_percent": 26.30012583237069,
            "alphabet": 3
          },
          {
            "name": "layers.2.weight",
            "symbols": 262144,
            "entropy_bits": 1.045967407952443,
            "lower_bound_bits": 274194.0801902852,
            "upper_bound_bits": 536338.0801902852,
            "achieved_bits": 326141.0,
            "achieved_bits_per_symbol": 1.2441291809082031,
            "gap_to_entropy_percent": 18.94531047995809,
            "alphabet": 3
          },
          {
            "name": "layers.4.weight",
            "symbols": 131072,
            "entropy_bits": 1.0564523770744811,
            "lower_bound_bits": 138471.3259679064,
            "upper_bound_bits": 269543.3259679064,
            "achieved_bits": 163596.0,
            "achieved_bits_per_symbol": 1.248138427734375,
            "gap_to_entropy_percent": 18.144315334942895,
            "alphabet": 3
          }
        ],
        "code_length_histogram": {
          "1": 3,
          "2": 6
        },
        "total_symbols": 524288,
        "total_achieved_bits": 648742.0,
        "total_entropy_lower_bits": 538559.9758999797,
        "overhead_over_entropy_percent": 20.458635812268945
      },
      "analytic": {
        "predicted_rmse": 0.02132804287263608,
        "least_squares_rmse": 0.019278001459347032,
        "numel": 524288,
        "layers": [
          {
            "name": "layers.0.weight",
            "rmse_stored": 0.02768071746433336,
            "rmse_least_squares": 0.025242981907654696,
            "improvement_percent": 8.80661984220492
          },
          {
            "name": "layers.2.weight",
            "rmse_stored": 0.0187706921842402,
            "rmse_least_squares": 0.016866255829199952,
            "improvement_percent": 10.14579716265981
          },
          {
            "name": "layers.4.weight",
            "rmse_stored": 0.018671951200042496,
            "rmse_least_squares": 0.01674562790952076,
            "improvement_percent": 10.316668407516783
          }
        ]
      },
      "analytic_relative_gap": 0.0,
      "layers": [
        {
          "name": "layers.0.weight",
          "kind": "ternary",
          "shape": [
            512,
            256
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.7137498376064693,
          "rmse": 0.02768071746433336,
          "bits": 175416,
          "bits_per_weight": 1.33831787109375,
          "sparsity": 0.7868881225585938
        },
        {
          "name": "layers.0.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 0.9999999999999999,
          "rmse": 0.0
        },
        {
          "name": "layers.2.weight",
          "kind": "ternary",
          "shape": [
            512,
            512
          ],
          "numel": 262144,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.750458222806544,
          "rmse": 0.0187706921842402,
          "bits": 342552,
          "bits_per_weight": 1.306732177734375,
          "sparsity": 0.7558708190917969
        },
        {
          "name": "layers.2.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "layers.4.weight",
          "kind": "ternary",
          "shape": [
            256,
            512
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.7548523032018409,
          "rmse": 0.018671951200042496,
          "bits": 171816,
          "bits_per_weight": 1.31085205078125,
          "sparsity": 0.751861572265625
        },
        {
          "name": "layers.4.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.weight",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_random"
    },
    {
      "mode": "ternary",
      "config": {
        "mode": "ternary",
        "threshold": 0.1,
        "prune_ratio": 0.25
      },
      "label": "ternary t=0.1 prune=25%",
      "archive_bytes": 126585,
      "fp32_bytes": 2104320,
      "ratio": 16.623770588932338,
      "bits_per_weight": 1.9249543795620438,
      "sparsity": 0.330169677734375,
      "encoded_params": 524288,
      "total_params": 526080,
      "cosine": 0.7880329211188557,
      "rmse": 0.017694880955252807,
      "cosine_including_raw": 0.8726936392419222,
      "rmse_including_raw": 0.01766471850427187,
      "encoded_numel": 524288,
      "max_abs_error": 0.06249915063381195,
      "encode_seconds": 0.061316344000033496,
      "decode_seconds": 0.17398115399987546,
      "weights_per_second": 3023775.7820618697,
      "bit_budget": {
        "codes": 872328,
        "scales": 40960,
        "codebooks": 0,
        "code_length_tables": 72,
        "raw_tensors": 57344,
        "container": 41976,
        "total": 1012680
      },
      "huffman": {
        "layers": [
          {
            "name": "layers.0.weight",
            "symbols": 131072,
            "entropy_bits": 1.5849409464666824,
            "lower_bound_bits": 207741.379735281,
            "upper_bound_bits": 338813.379735281,
            "achieved_bits": 218161.0,
            "achieved_bits_per_symbol": 1.6644363403320312,
            "gap_to_entropy_percent": 5.015669135343392,
            "alphabet": 3
          },
          {
            "name": "layers.2.weight",
            "symbols": 262144,
            "entropy_bits": 1.5849072056522169,
            "lower_bound_bits": 415473.91451849474,
            "upper_bound_bits": 677617.9145184947,
            "achieved_bits": 436129.0,
            "achieved_bits_per_symbol": 1.6637001037597656,
            "gap_to_entropy_percent": 4.971451819169692,
            "alphabet": 3
          },
          {
            "name": "layers.4.weight",
            "symbols": 131072,
            "entropy_bits": 1.5848860818614736,
            "lower_bound_bits": 207734.18852174707,
            "upper_bound_bits": 338806.18852174707,
            "achieved_bits": 218022.0,
            "achieved_bits_per_symbol": 1.6633758544921875,
            "gap_to_entropy_percent": 4.95239206962601,
            "alphabet": 3
          }
        ],
        "code_length_histogram": {
          "1": 3,
          "2": 6
        },
        "total_symbols": 524288,
        "total_achieved_bits": 872312.0,
        "total_entropy_lower_bits": 830949.4827755229,
        "overhead_over_entropy_percent": 4.9777414971508005
      },
      "analytic": {
        "predicted_rmse": 0.017694880955252807,
        "least_squares_rmse": 0.017556859550523423,
        "numel": 524288,
        "layers": [
          {
            "name": "layers.0.weight",
            "rmse_stored": 0.02231665486852059,
            "rmse_least_squares": 0.02213009608653369,
            "improvement_percent": 0.8359621237413073
          },
          {
            "name": "layers.2.weight",
            "rmse_stored": 0.015857366262922598,
            "rmse_least_squares": 0.01573873613738899,
            "improvement_percent": 0.7481073689455497
          },
          {
            "name": "layers.4.weight",
            "rmse_stored": 0.015858437311685503,
            "rmse_least_squares": 0.0157421880913455,
            "improvement_percent": 0.7330433513417001
          }
        ]
      },
      "analytic_relative_gap": 0.0,
      "layers": [
        {
          "name": "layers.0.weight",
          "kind": "ternary",
          "shape": [
            512,
            256
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.7892744774499094,
          "rmse": 0.02231665486852059,
          "bits": 234576,
          "bits_per_weight": 1.7896728515625,
          "sparsity": 0.33333587646484375
        },
        {
          "name": "layers.0.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 0.9999999999999999,
          "rmse": 0.0
        },
        {
          "name": "layers.2.weight",
          "kind": "ternary",
          "shape": [
            512,
            512
          ],
          "numel": 262144,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.7871670854218031,
          "rmse": 0.015857366262922598,
          "bits": 452544,
          "bits_per_weight": 1.726318359375,
          "sparsity": 0.32936859130859375
        },
        {
          "name": "layers.2.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "layers.4.weight",
          "kind": "ternary",
          "shape": [
            256,
            512
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.7872974052092461,
          "rmse": 0.015858437311685503,
          "bits": 226240,
          "bits_per_weight": 1.72607421875,
          "sparsity": 0.32860565185546875
        },
        {
          "name": "layers.4.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.weight",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_random"
    },
    {
      "mode": "ternary",
      "config": {
        "mode": "ternary",
        "threshold": 0.1,
        "prune_ratio": 0.5
      },
      "label": "ternary t=0.1 prune=50%",
      "archive_bytes": 112313,
      "fp32_bytes": 2104320,
      "ratio": 18.73621041197368,
      "bits_per_weight": 1.7079227493917275,
      "sparsity": 0.5530223846435547,
      "encoded_params": 524288,
      "total_params": 526080,
      "cosine": 0.6458039546245135,
      "rmse": 0.021849822782275766,
      "cosine_including_raw": 0.7967578568503731,
      "rmse_including_raw": 0.021812577662309988,
      "encoded_numel": 524288,
      "max_abs_error": 0.06249915063381195,
      "encode_seconds": 0.023817805000135195,
      "decode_seconds": 0.1764296670000931,
      "weights_per_second": 2981811.443308581,
      "bit_budget": {
        "codes": 758640,
        "scales": 40960,
        "codebooks": 0,
        "code_length_tables": 72,
        "raw_tensors": 57344,
        "container": 41488,
        "total": 898504
      },
      "huffman": {
        "layers": [
          {
            "name": "layers.0.weight",
            "symbols": 131072,
            "entropy_bits": 1.436622704983566,
            "lower_bound_bits": 188301.01118760597,
            "upper_bound_bits": 319373.01118760597,
            "achieved_bits": 189438.0,
            "achieved_bits_per_symbol": 1.4452972412109375,
            "gap_to_entropy_percent": 0.6038145016976193,
            "alphabet": 3
          },
          {
            "name": "layers.2.weight",
            "symbols": 262144,
            "entropy_bits": 1.4390797876757873,
            "lower_bound_bits": 377246.1318604816,
            "upper_bound_bits": 639390.1318604816,
            "achieved_bits": 379363.0,
            "achieved_bits_per_symbol": 1.4471549987792969,
            "gap_to_entropy_percent": 0.56113713587429,
            "alphabet": 3
          },
          {
            "name": "layers.4.weight",
            "symbols": 131072,
            "entropy_bits": 1.4405761667812973,
            "lower_bound_bits": 188819.1993323582,
            "upper_bound_bits": 319891.1993323582,
            "achieved_bits": 189832.0,
            "achieved_bits_per_symbol": 1.44830322265625,
            "gap_to_entropy_percent": 0.5363864857085288,
            "alphabet": 3
          }
        ],
        "code_length_histogram": {
          "1": 3,
          "2": 6
        },
        "total_symbols": 524288,
        "total_achieved_bits": 758633.0,
        "total_entropy_lower_bits": 754366.3423804458,
        "overhead_over_entropy_percent": 0.5655949079184097
      },
      "analytic": {
        "predicted_rmse": 0.021849822782275766,
        "least_squares_rmse": 0.02177626744460245,
        "numel": 524288,
        "layers": [
          {
            "name": "layers.0.weight",
            "rmse_stored": 0.027566279476445386,
            "rmse_least_squares": 0.027467959022730644,
            "improvement_percent": 0.356669291547862
          },
          {
            "name": "layers.2.weight",
            "rmse_stored": 0.019579639343328133,
            "rmse_least_squares": 0.019515490215720663,
            "improvement_percent": 0.32763181426693766
          },
          {
            "name": "layers.4.weight",
            "rmse_stored": 0.019571272433450217,
            "rmse_least_squares": 0.019509633663429525,
            "improvement_percent": 0.31494513312962935
          }
        ]
      },
      "analytic_relative_gap": 0.0,
      "layers": [
        {
          "name": "layers.0.weight",
          "kind": "ternary",
          "shape": [
            512,
            256
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.6475384391325874,
          "rmse": 0.027566279476445386,
          "bits": 205848,
          "bits_per_weight": 1.57049560546875,
          "sparsity": 0.5547027587890625
        },
        {
          "name": "layers.0.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 0.9999999999999999,
          "rmse": 0.0
        },
        {
          "name": "layers.2.weight",
          "kind": "ternary",
          "shape": [
            512,
            512
          ],
          "numel": 262144,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.6444117529790132,
          "rmse": 0.019579639343328133,
          "bits": 395776,
          "bits_per_weight": 1.509765625,
          "sparsity": 0.5528450012207031
        },
        {
          "name": "layers.2.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "layers.4.weight",
          "kind": "ternary",
          "shape": [
            256,
            512
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.6451278539030618,
          "rmse": 0.019571272433450217,
          "bits": 198048,
          "bits_per_weight": 1.510986328125,
          "sparsity": 0.55169677734375
        },
        {
          "name": "layers.4.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.weight",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_random"
    },
    {
      "mode": "ternary",
      "config": {
        "mode": "ternary",
        "threshold": 0.1,
        "prune_ratio": 0.75
      },
      "label": "ternary t=0.1 prune=75%",
      "archive_bytes": 97785,
      "fp32_bytes": 2104320,
      "ratio": 21.519865009970854,
      "bits_per_weight": 1.4869981751824817,
      "sparsity": 0.7759056091308594,
      "encoded_params": 524288,
      "total_params": 526080,
      "cosine": 0.45809128787484144,
      "rmse": 0.02538466380072366,
      "cosine_including_raw": 0.7114681394792765,
      "rmse_including_raw": 0.025341393020938744,
      "encoded_numel": 524288,
      "max_abs_error": 0.06249915063381195,
      "encode_seconds": 0.016931745999954728,
      "decode_seconds": 0.1640732759999537,
      "weights_per_second": 3206372.2552851844,
      "bit_budget": {
        "codes": 641792,
        "scales": 40960,
        "codebooks": 0,
        "code_length_tables": 72,
        "raw_tensors": 57344,
        "container": 42112,
        "total": 782280
      },
      "huffman": {
        "layers": [
          {
            "name": "layers.0.weight",
            "symbols": 131072,
            "entropy_bits": 0.9903991830481371,
            "lower_bound_bits": 129813.60172048543,
            "upper_bound_bits": 260885.60172048543,
            "achieved_bits": 160385.0,
            "achieved_bits_per_symbol": 1.2236404418945312,
            "gap_to_entropy_percent": 23.550227306180815,
            "alphabet": 3
          },
          {
            "name": "layers.2.weight",
            "symbols": 262144,
            "entropy_bits": 0.9919975884278557,
            "lower_bound_bits": 260046.2158208318,
            "upper_bound_bits": 522190.2158208318,
            "achieved_bits": 320920.0,
            "achieved_bits_per_symbol": 1.224212646484375,
            "gap_to_entropy_percent": 23.408832921110225,
            "alphabet": 3
          },
          {
            "name": "layers.4.weight",
            "symbols": 131072,
            "entropy_bits": 0.9922741161410149,
            "lower_bound_bits": 130059.3529508351,
            "upper_bound_bits": 261131.3529508351,
            "achieved_bits": 160473.0,
            "achieved_bits_per_symbol": 1.2243118286132812,
            "gap_to_entropy_percent": 23.38443668919514,
            "alphabet": 3
          }
        ],
        "code_length_histogram": {
          "1": 3,
          "2": 6
        },
        "total_symbols": 524288,
        "total_achieved_bits": 641778.0,
        "total_entropy_lower_bits": 519919.17049215233,
        "overhead_over_entropy_percent": 23.43803352980749
      },
      "analytic": {
        "predicted_rmse": 0.02538466380072366,
        "least_squares_rmse": 0.025354256984326536,
        "numel": 524288,
        "layers": [
          {
            "name": "layers.0.weight",
            "rmse_stored": 0.032051274952389464,
            "rmse_least_squares": 0.03201122722659747,
            "improvement_percent": 0.1249489321453856
          },
          {
            "name": "layers.2.weight",
            "rmse_stored": 0.022734059877809493,
            "rmse_least_squares": 0.022707554358144946,
            "improvement_percent": 0.11658946887185273
          },
          {
            "name": "layers.4.weight",
            "rmse_stored": 0.022728076072861016,
            "rmse_least_squares": 0.022701732764263023,
            "improvement_percent": 0.1159064608616367
          }
        ]
      },
      "analytic_relative_gap": 0.0,
      "layers": [
        {
          "name": "layers.0.weight",
          "kind": "ternary",
          "shape": [
            512,
            256
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.4598111864273108,
          "rmse": 0.032051274952389464,
          "bits": 176800,
          "bits_per_weight": 1.348876953125,
          "sparsity": 0.7763595581054688
        },
        {
          "name": "layers.0.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 0.9999999999999999,
          "rmse": 0.0
        },
        {
          "name": "layers.2.weight",
          "kind": "ternary",
          "shape": [
            512,
            512
          ],
          "numel": 262144,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.45651364618617885,
          "rmse": 0.022734059877809493,
          "bits": 337328,
          "bits_per_weight": 1.28680419921875,
          "sparsity": 0.775787353515625
        },
        {
          "name": "layers.2.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "layers.4.weight",
          "kind": "ternary",
          "shape": [
            256,
            512
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.45780515127823107,
          "rmse": 0.022728076072861016,
          "bits": 168696,
          "bits_per_weight": 1.28704833984375,
          "sparsity": 0.7756881713867188
        },
        {
          "name": "layers.4.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.weight",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_random"
    },
    {
      "mode": "codebook",
      "config": {
        "mode": "codebook",
        "codebook_size": 4
      },
      "label": "codebook k=4",
      "archive_bytes": 143673,
      "fp32_bytes": 2104320,
      "ratio": 14.646593305631539,
      "bits_per_weight": 2.184808394160584,
      "sparsity": 0.0,
      "encoded_params": 524288,
      "total_params": 526080,
      "cosine": 0.9682035117683193,
      "rmse": 0.007135677730308776,
      "cosine_including_raw": 0.9802358850567725,
      "rmse_including_raw": 0.00712351417567075,
      "encoded_numel": 524288,
      "max_abs_error": 0.015717752277851105,
      "encode_seconds": 0.07828296200000295,
      "decode_seconds": 0.17169102799994107,
      "weights_per_second": 3064108.8595507774,
      "bit_budget": {
        "codes": 1048576,
        "scales": 0,
        "codebooks": 384,
        "code_length_tables": 96,
        "raw_tensors": 57344,
        "container": 42984,
        "total": 1149384
      },
      "huffman": {
        "layers": [
          {
            "name": "layers.0.weight",
            "symbols": 131072,
            "entropy_bits": 1.9999082738069678,
            "lower_bound_bits": 262131.97726442688,
            "upper_bound_bits": 393203.9772644269,
            "achieved_bits": 262144.0,
            "achieved_bits_per_symbol": 2.0,
            "gap_to_entropy_percent": 0.004586520003613259,
            "alphabet": 4
          },
          {
            "name": "layers.2.weight",
            "symbols": 262144,
            "entropy_bits": 1.9999889752796856,
            "lower_bound_bits": 524285.1099357179,
            "upper_bound_bits": 786429.1099357179,
            "achieved_bits": 524288.0,
            "achieved_bits_per_symbol": 2.0,
            "gap_to_entropy_percent": 0.0005512390543582768,
            "alphabet": 4
          },
          {
            "name": "layers.4.weight",
            "symbols": 131072,
            "entropy_bits": 1.9999587334048843,
            "lower_bound_bits": 262138.591104845,
            "upper_bound_bits": 393210.591104845,
            "achieved_bits": 262144.0,
            "achieved_bits_per_symbol": 2.0,
            "gap_to_entropy_percent": 0.002063372329952351,
            "alphabet": 4
          }
        ],
        "code_length_histogram": {
          "2": 12
        },
        "total_symbols": 524288,
        "total_achieved_bits": 1048576.0,
        "total_entropy_lower_bits": 1048555.6783049898,
        "overhead_over_entropy_percent": 0.0019380654199485647
      },
      "analytic": null,
      "analytic_relative_gap": null,
      "layers": [
        {
          "name": "layers.0.weight",
          "kind": "codebook",
          "shape": [
            512,
            256
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9680444092626346,
          "rmse": 0.00904047067011552,
          "bits": 262304,
          "bits_per_weight": 2.001220703125,
          "sparsity": 0.0
        },
        {
          "name": "layers.0.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 0.9999999999999999,
          "rmse": 0.0
        },
        {
          "name": "layers.2.weight",
          "kind": "codebook",
          "shape": [
            512,
            512
          ],
          "numel": 262144,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9683292182756954,
          "rmse": 0.006372562039117011,
          "bits": 524448,
          "bits_per_weight": 2.0006103515625,
          "sparsity": 0.0
        },
        {
          "name": "layers.2.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "layers.4.weight",
          "kind": "codebook",
          "shape": [
            256,
            512
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9682705547513871,
          "rmse": 0.006381409159526534,
          "bits": 262304,
          "bits_per_weight": 2.001220703125,
          "sparsity": 0.0
        },
        {
          "name": "layers.4.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.weight",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_random"
    },
    {
      "mode": "codebook",
      "config": {
        "mode": "codebook",
        "codebook_size": 8
      },
      "label": "codebook k=8",
      "archive_bytes": 209209,
      "fp32_bytes": 2104320,
      "ratio": 10.05845828812336,
      "bits_per_weight": 3.1814020681265207,
      "sparsity": 0.0,
      "encoded_params": 524288,
      "total_params": 526080,
      "cosine": 0.9921461122903128,
      "rmse": 0.0035679000706166026,
      "cosine_including_raw": 0.9951858007356509,
      "rmse_including_raw": 0.003561818226179388,
      "encoded_numel": 524288,
      "max_abs_error": 0.007892372086644173,
      "encode_seconds": 0.07697267900016413,
      "decode_seconds": 0.172108481000123,
      "weights_per_second": 3056676.7944435235,
      "bit_budget": {
        "codes": 1572864,
        "scales": 0,
        "codebooks": 768,
        "code_length_tables": 192,
        "raw_tensors": 57344,
        "container": 42504,
        "total": 1673672
      },
      "huffman": {
        "layers": [
          {
            "name": "layers.0.weight",
            "symbols": 131072,
            "entropy_bits": 2.9999415007089802,
            "lower_bound_bits": 393208.33238092746,
            "upper_bound_bits": 524280.33238092746,
            "achieved_bits": 393216.0,
            "achieved_bits_per_symbol": 3.0,
            "gap_to_entropy_percent": 0.0019500143921380442,
            "alphabet": 8
          },
          {
            "name": "layers.2.weight",
            "symbols": 262144,
            "entropy_bits": 2.9998609465575505,
            "lower_bound_bits": 786395.5479743825,
            "upper_bound_bits": 1048539.5479743825,
            "achieved_bits": 786432.0,
            "achieved_bits_per_symbol": 3.0,
            "gap_to_entropy_percent": 0.0046353296011547584,
            "alphabet": 8
          },
          {
            "name": "layers.4.weight",
            "symbols": 131072,
            "entropy_bits": 2.999966977363358,
            "lower_bound_bits": 393211.67165697005,
            "upper_bound_bits": 524283.67165697005,
            "achieved_bits": 393216.0,
            "achieved_bits_per_symbol": 3.0,
            "gap_to_entropy_percent": 0.00110076667148018,
            "alphabet": 8
          }
        ],
        "code_length_histogram": {
          "3": 24
        },
        "total_symbols": 524288,
        "total_achieved_bits": 1572864.0,
        "total_entropy_lower_bits": 1572815.55201228,
        "overhead_over_entropy_percent": 0.003080334986393929
      },
      "analytic": null,
      "analytic_relative_gap": null,
      "layers": [
        {
          "name": "layers.0.weight",
          "kind": "codebook",
          "shape": [
            512,
            256
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9921298992801162,
          "rmse": 0.004513861925313741,
          "bits": 393536,
          "bits_per_weight": 3.00244140625,
          "sparsity": 0.0
        },
        {
          "name": "layers.0.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 0.9999999999999999,
          "rmse": 0.0
        },
        {
          "name": "layers.2.weight",
          "kind": "codebook",
          "shape": [
            512,
            512
          ],
          "numel": 262144,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9921588053063622,
          "rmse": 0.0031899404079215104,
          "bits": 786752,
          "bits_per_weight": 3.001220703125,
          "sparsity": 0.0
        },
        {
          "name": "layers.2.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "layers.4.weight",
          "kind": "codebook",
          "shape": [
            256,
            512
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9921531162912564,
          "rmse": 0.0031926876707009484,
          "bits": 393536,
          "bits_per_weight": 3.00244140625,
          "sparsity": 0.0
        },
        {
          "name": "layers.4.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.weight",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_random"
    },
    {
      "mode": "codebook",
      "config": {
        "mode": "codebook",
        "codebook_size": 16
      },
      "label": "codebook k=16",
      "archive_bytes": 274745,
      "fp32_bytes": 2104320,
      "ratio": 7.659174871244245,
      "bits_per_weight": 4.177995742092458,
      "sparsity": 0.0,
      "encoded_params": 524288,
      "total_params": 526080,
      "cosine": 0.998041732064808,
      "rmse": 0.0017842149825361738,
      "cosine_including_raw": 0.9987553100174398,
      "rmse_including_raw": 0.0017811736210769943,
      "encoded_numel": 524288,
      "max_abs_error": 0.003966795280575752,
      "encode_seconds": 0.11583684299989727,
      "decode_seconds": 0.18434582199984106,
      "weights_per_second": 2853766.8730048765,
      "bit_budget": {
        "codes": 2097152,
        "scales": 0,
        "codebooks": 1536,
        "code_length_tables": 384,
        "raw_tensors": 57344,
        "container": 41544,
        "total": 2197960
      },
      "huffman": {
        "layers": [
          {
            "name": "layers.0.weight",
            "symbols": 131072,
            "entropy_bits": 3.999842769034119,
            "lower_bound_bits": 524267.39142284007,
            "upper_bound_bits": 655339.3914228401,
            "achieved_bits": 524288.0,
            "achieved_bits_per_symbol": 4.0,
            "gap_to_entropy_percent": 0.003930928662954081,
            "alphabet": 16
          },
          {
            "name": "layers.2.weight",
            "symbols": 262144,
            "entropy_bits": 3.999835010078172,
            "lower_bound_bits": 1048532.7488819323,
            "upper_bound_bits": 1310676.7488819323,
            "achieved_bits": 1048576.0,
            "achieved_bits_per_symbol": 4.0,
            "gap_to_entropy_percent": 0.004124918188175286,
            "alphabet": 16
          },
          {
            "name": "layers.4.weight",
            "symbols": 131072,
            "entropy_bits": 3.9998506513780225,
            "lower_bound_bits": 524268.42457742017,
            "upper_bound_bits": 655340.4245774201,
            "achieved_bits": 524288.0,
            "achieved_bits_per_symbol": 4.0,
            "gap_to_entropy_percent": 0.003733854960952243,
            "alphabet": 16
          }
        ],
        "code_length_histogram": {
          "4": 48
        },
        "total_symbols": 524288,
        "total_achieved_bits": 2097152.0,
        "total_entropy_lower_bits": 2097068.5648821925,
        "overhead_over_entropy_percent": 0.00397865473760195
      },
      "analytic": null,
      "analytic_relative_gap": null,
      "layers": [
        {
          "name": "layers.0.weight",
          "kind": "codebook",
          "shape": [
            512,
            256
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9980415632763465,
          "rmse": 0.002255049369796159,
          "bits": 524928,
          "bits_per_weight": 4.0048828125,
          "sparsity": 0.0
        },
        {
          "name": "layers.0.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 0.9999999999999999,
          "rmse": 0.0
        },
        {
          "name": "layers.2.weight",
          "kind": "codebook",
          "shape": [
            512,
            512
          ],
          "numel": 262144,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9980395012445208,
          "rmse": 0.0015974019824906774,
          "bits": 1049216,
          "bits_per_weight": 4.00244140625,
          "sparsity": 0.0
        },
        {
          "name": "layers.2.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "layers.4.weight",
          "kind": "codebook",
          "shape": [
            256,
            512
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9980465296884278,
          "rmse": 0.0015953239696305862,
          "bits": 524928,
          "bits_per_weight": 4.0048828125,
          "sparsity": 0.0
        },
        {
          "name": "layers.4.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.weight",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_random"
    },
    {
      "mode": "codebook",
      "config": {
        "mode": "codebook",
        "codebook_size": 32
      },
      "label": "codebook k=32",
      "archive_bytes": 340473,
      "fp32_bytes": 2104320,
      "ratio": 6.180578195627847,
      "bits_per_weight": 5.1775091240875915,
      "sparsity": 0.0,
      "encoded_params": 524288,
      "total_params": 526080,
      "cosine": 0.9995119398992122,
      "rmse": 0.000891062936325473,
      "cosine_including_raw": 0.9996482101396195,
      "rmse_including_raw": 0.0008895440218069965,
      "encoded_numel": 524288,
      "max_abs_error": 0.002044219523668289,
      "encode_seconds": 0.15243536999992102,
      "decode_seconds": 0.1876531469999918,
      "weights_per_second": 2803470.170420446,
      "bit_budget": {
        "codes": 2621440,
        "scales": 0,
        "codebooks": 3072,
        "code_length_tables": 768,
        "raw_tensors": 57344,
        "container": 41160,
        "total": 2723784
      },
      "huffman": {
        "layers": [
          {
            "name": "layers.0.weight",
            "symbols": 131072,
            "entropy_bits": 4.9996644429965125,
            "lower_bound_bits": 655316.0178724389,
            "upper_bound_bits": 786388.0178724389,
            "achieved_bits": 655360.0,
            "achieved_bits_per_symbol": 5.0,
            "gap_to_entropy_percent": 0.006711590493990727,
            "alphabet": 32
          },
          {
            "name": "layers.2.weight",
            "symbols": 262144,
            "entropy_bits": 4.999785370960258,
            "lower_bound_bits": 1310663.736285006,
            "upper_bound_bits": 1572807.736285006,
            "achieved_bits": 1310720.0,
            "achieved_bits_per_symbol": 5.0,
            "gap_to_entropy_percent": 0.004292765065239124,
            "alphabet": 32
          },
          {
            "name": "layers.4.weight",
            "symbols": 131072,
            "entropy_bits": 4.999775283788301,
            "lower_bound_bits": 655330.5459967002,
            "upper_bound_bits": 786402.5459967002,
            "achieved_bits": 655360.0,
            "achieved_bits_per_symbol": 5.0,
            "gap_to_entropy_percent": 0.004494526232567964,
            "alphabet": 32
          }
        ],
        "code_length_histogram": {
          "5": 96
        },
        "total_symbols": 524288,
        "total_achieved_bits": 2621440.0,
        "total_entropy_lower_bits": 2621310.300154145,
        "overhead_over_entropy_percent": 0.004947901278518074
      },
      "analytic": null,
      "analytic_relative_gap": null,
      "layers": [
        {
          "name": "layers.0.weight",
          "kind": "codebook",
          "shape": [
            512,
            256
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9995117702982947,
          "rmse": 0.0011263497063717632,
          "bits": 656640,
          "bits_per_weight": 5.009765625,
          "sparsity": 0.0
        },
        {
          "name": "layers.0.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 0.9999999999999999,
          "rmse": 0.0
        },
        {
          "name": "layers.2.weight",
          "kind": "codebook",
          "shape": [
            512,
            512
          ],
          "numel": 262144,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9995123950656429,
          "rmse": 0.0007969421960694832,
          "bits": 1312000,
          "bits_per_weight": 5.0048828125,
          "sparsity": 0.0
        },
        {
          "name": "layers.2.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "layers.4.weight",
          "kind": "codebook",
          "shape": [
            256,
            512
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9995113706665086,
          "rmse": 0.0007981699300124237,
          "bits": 656640,
          "bits_per_weight": 5.009765625,
          "sparsity": 0.0
        },
        {
          "name": "layers.4.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.weight",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_random"
    },
    {
      "mode": "codebook",
      "config": {
        "mode": "codebook",
        "codebook_size": 64
      },
      "label": "codebook k=64",
      "archive_bytes": 406457,
      "fp32_bytes": 2104320,
      "ratio": 5.177226619297982,
      "bits_per_weight": 6.180915450121654,
      "sparsity": 0.0,
      "encoded_params": 524288,
      "total_params": 526080,
      "cosine": 0.999877797264208,
      "rmse": 0.0004459139130802364,
      "cosine_including_raw": 0.9999143046055293,
      "rmse_including_raw": 0.0004451537923106149,
      "encoded_numel": 524288,
      "max_abs_error": 0.0010357685387134552,
      "encode_seconds": 0.20647449800003415,
      "decode_seconds": 0.19806218000007902,
      "weights_per_second": 2656135.5630832203,
      "bit_budget": {
        "codes": 3145728,
        "scales": 0,
        "codebooks": 6144,
        "code_length_tables": 1536,
        "raw_tensors": 57344,
        "container": 40904,
        "total": 3251656
      },
      "huffman": {
        "layers": [
          {
            "name": "layers.0.weight",
            "symbols": 131072,
            "entropy_bits": 5.999432397382205,
            "lower_bound_bits": 786357.6031896804,
            "upper_bound_bits": 917429.6031896804,
            "achieved_bits": 786432.0,
            "achieved_bits_per_symbol": 6.0,
            "gap_to_entropy_percent": 0.009460938638850003,
            "alphabet": 64
          },
          {
            "name": "layers.2.weight",
            "symbols": 262144,
            "entropy_bits": 5.999576303339828,
            "lower_bound_bits": 1572752.930462716,
            "upper_bound_bits": 1834896.930462716,
            "achieved_bits": 1572864.0,
            "achieved_bits_per_symbol": 6.0,
            "gap_to_entropy_percent": 0.0070621097015832746,
            "alphabet": 64
          },
          {
            "name": "layers.4.weight",
            "symbols": 131072,
            "entropy_bits": 5.999432468557192,
            "lower_bound_bits": 786357.6125187282,
            "upper_bound_bits": 917429.6125187282,
            "achieved_bits": 786432.0,
            "achieved_bits_per_symbol": 6.0,
            "gap_to_entropy_percent": 0.009459752164597823,
            "alphabet": 64
          }
        ],
        "code_length_histogram": {
          "6": 192
        },
        "total_symbols": 524288,
        "total_achieved_bits": 3145728.0,
        "total_entropy_lower_bits": 3145468.1461711247,
        "overhead_over_entropy_percent": 0.00826121317398787
      },
      "analytic": null,
      "analytic_relative_gap": null,
      "layers": [
        {
          "name": "layers.0.weight",
          "kind": "codebook",
          "shape": [
            512,
            256
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9998776317297495,
          "rmse": 0.0005639428685512832,
          "bits": 788992,
          "bits_per_weight": 6.01953125,
          "sparsity": 0.0
        },
        {
          "name": "layers.0.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 0.9999999999999999,
          "rmse": 0.0
        },
        {
          "name": "layers.2.weight",
          "kind": "codebook",
          "shape": [
            512,
            512
          ],
          "numel": 262144,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9998778297239684,
          "rmse": 0.00039894549673940785,
          "bits": 1575424,
          "bits_per_weight": 6.009765625,
          "sparsity": 0.0
        },
        {
          "name": "layers.2.bias",
          "kind": "raw",
          "shape": [
            512
          ],
          "numel": 512,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "layers.4.weight",
          "kind": "codebook",
          "shape": [
            256,
            512
          ],
          "numel": 131072,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9998780627879443,
          "rmse": 0.0003987609481719078,
          "bits": 788992,
          "bits_per_weight": 6.01953125,
          "sparsity": 0.0
        },
        {
          "name": "layers.4.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.weight",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        },
        {
          "name": "norm.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_random"
    },
    {
      "mode": "ternary",
      "config": {
        "mode": "ternary",
        "threshold": 0.0,
        "prune_ratio": 0.0
      },
      "label": "ternary t=0",
      "archive_bytes": 18047,
      "fp32_bytes": 297024,
      "ratio": 16.458358729982823,
      "bits_per_weight": 1.9443007972419737,
      "sparsity": 0.0,
      "encoded_params": 73728,
      "total_params": 74256,
      "cosine": 0.8469221771245735,
      "rmse": 0.02757212788157007,
      "cosine_including_raw": 0.8520156229707307,
      "rmse_including_raw": 0.02747392685980638,
      "encoded_numel": 73728,
      "max_abs_error": 0.2099253088235855,
      "encode_seconds": 0.006450416000006953,
      "decode_seconds": 0.022547830000121394,
      "weights_per_second": 3293265.9151501595,
      "bit_budget": {
        "codes": 73728,
        "scales": 16896,
        "codebooks": 0,
        "code_length_tables": 72,
        "raw_tensors": 16896,
        "container": 36784,
        "total": 144376
      },
      "huffman": {
        "layers": [
          {
            "name": "0.weight",
            "symbols": 4096,
            "entropy_bits": 0.9999915728336992,
            "lower_bound_bits": 4095.965482326832,
            "upper_bound_bits": 8191.965482326832,
            "achieved_bits": 4096.0,
            "achieved_bits_per_symbol": 1.0,
            "gap_to_entropy_percent": 0.0008427237318420211,
            "alphabet": 3
          },
          {
            "name": "2.weight",
            "symbols": 65536,
            "entropy_bits": 0.9937537816168657,
            "lower_bound_bits": 65126.64783204291,
            "upper_bound_bits": 130662.64783204292,
            "achieved_bits": 65536.0,
            "achieved_bits_per_symbol": 1.0,
            "gap_to_entropy_percent": 0.6285478856715931,
            "alphabet": 3
          },
          {
            "name": "4.weight",
            "symbols": 4096,
            "entropy_bits": 0.9999709347368158,
            "lower_bound_bits": 4095.8809486819973,
            "upper_bound_bits": 8191.880948681997,
            "achieved_bits": 4096.0,
            "achieved_bits_per_symbol": 1.0,
            "gap_to_entropy_percent": 0.0029066107998243496,
            "alphabet": 3
          }
        ],
        "code_length_histogram": {
          "1": 6
        },
        "total_symbols": 73728,
        "total_achieved_bits": 73728.0,
        "total_entropy_lower_bits": 73318.49426305173,
        "overhead_over_entropy_percent": 0.5585299330876037
      },
      "analytic": {
        "predicted_rmse": 0.02757212788157007,
        "least_squares_rmse": 0.027572127881570006,
        "numel": 73728,
        "layers": [
          {
            "name": "0.weight",
            "rmse_stored": 0.06936684501634333,
            "rmse_least_squares": 0.06936684501634316,
            "improvement_percent": 2.4424906541753444e-13
          },
          {
            "name": "2.weight",
            "rmse_stored": 0.022994549236489536,
            "rmse_least_squares": 0.022994549236489484,
            "improvement_percent": 2.220446049250313e-13
          },
          {
            "name": "4.weight",
            "rmse_stored": 0.020303998265536447,
            "rmse_least_squares": 0.020303998265536412,
            "improvement_percent": 1.6653345369377348e-13
          }
        ]
      },
      "analytic_relative_gap": 0.0,
      "layers": [
        {
          "name": "0.weight",
          "kind": "ternary",
          "shape": [
            256,
            16
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.8672036304238725,
          "rmse": 0.06936684501634333,
          "bits": 12312,
          "bits_per_weight": 3.005859375,
          "sparsity": 0.0
        },
        {
          "name": "0.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "2.weight",
          "kind": "ternary",
          "shape": [
            256,
            256
          ],
          "numel": 65536,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.8329047549171503,
          "rmse": 0.022994549236489536,
          "bits": 73752,
          "bits_per_weight": 1.1253662109375,
          "sparsity": 0.0
        },
        {
          "name": "2.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "4.weight",
          "kind": "ternary",
          "shape": [
            16,
            256
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.8364453725137275,
          "rmse": 0.020303998265536447,
          "bits": 4632,
          "bits_per_weight": 1.130859375,
          "sparsity": 0.0
        },
        {
          "name": "4.bias",
          "kind": "raw",
          "shape": [
            16
          ],
          "numel": 16,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_trained"
    },
    {
      "mode": "ternary",
      "config": {
        "mode": "ternary",
        "threshold": 0.05,
        "prune_ratio": 0.0
      },
      "label": "ternary t=0.05",
      "archive_bytes": 22911,
      "fp32_bytes": 297024,
      "ratio": 12.964252978918424,
      "bits_per_weight": 2.4683257918552037,
      "sparsity": 0.12980143229166666,
      "encoded_params": 73728,
      "total_params": 74256,
      "cosine": 0.886302544104372,
      "rmse": 0.02442981623857054,
      "cosine_including_raw": 0.8898056213844227,
      "rmse_including_raw": 0.024342805901494707,
      "encoded_numel": 73728,
      "max_abs_error": 0.2099253088235855,
      "encode_seconds": 0.003336297000032573,
      "decode_seconds": 0.023777380999945308,
      "weights_per_second": 3122968.0005619964,
      "bit_budget": {
        "codes": 112416,
        "scales": 16896,
        "codebooks": 0,
        "code_length_tables": 72,
        "raw_tensors": 16896,
        "container": 37008,
        "total": 183288
      },
      "huffman": {
        "layers": [
          {
            "name": "0.weight",
            "symbols": 4096,
            "entropy_bits": 1.3266575586757785,
            "lower_bound_bits": 5433.989360335989,
            "upper_bound_bits": 9529.989360335989,
            "achieved_bits": 6310.0,
            "achieved_bits_per_symbol": 1.54052734375,
            "gap_to_entropy_percent": 16.120948746389274,
            "alphabet": 3
          },
          {
            "name": "2.weight",
            "symbols": 65536,
            "entropy_bits": 1.4280199784400687,
            "lower_bound_bits": 93586.71730704834,
            "upper_bound_bits": 159122.71730704833,
            "achieved_bits": 99751.0,
            "achieved_bits_per_symbol": 1.5220794677734375,
            "gap_to_entropy_percent": 6.586706821575206,
            "alphabet": 3
          },
          {
            "name": "4.weight",
            "symbols": 4096,
            "entropy_bits": 1.3816046533879622,
            "lower_bound_bits": 5659.052660277093,
            "upper_bound_bits": 9755.052660277093,
            "achieved_bits": 6347.0,
            "achieved_bits_per_symbol": 1.549560546875,
            "gap_to_entropy_percent": 12.156581340051043,
            "alphabet": 3
          }
        ],
        "code_length_histogram": {
          "1": 3,
          "2": 6
        },
        "total_symbols": 73728,
        "total_achieved_bits": 112408.0,
        "total_entropy_lower_bits": 104679.75932766144,
        "overhead_over_entropy_percent": 7.38274593099526
      },
      "analytic": {
        "predicted_rmse": 0.02442981623857054,
        "least_squares_rmse": 0.023904307009743237,
        "numel": 73728,
        "layers": [
          {
            "name": "0.weight",
            "rmse_stored": 0.062494949422237024,
            "rmse_least_squares": 0.061454721685084555,
            "improvement_percent": 1.6644988863409371
          },
          {
            "name": "2.weight",
            "rmse_stored": 0.020167138993422023,
            "rmse_least_squares": 0.019668176336383077,
            "improvement_percent": 2.474137046418401
          },
          {
            "name": "4.weight",
            "rmse_stored": 0.018156320110028726,
            "rmse_least_squares": 0.01787200887737367,
            "improvement_percent": 1.565907799224231
          }
        ]
      },
      "analytic_relative_gap": 0.0,
      "layers": [
        {
          "name": "0.weight",
          "kind": "ternary",
          "shape": [
            256,
            16
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.8958252141532181,
          "rmse": 0.062494949422237024,
          "bits": 14528,
          "bits_per_weight": 3.546875,
          "sparsity": 0.081787109375
        },
        {
          "name": "0.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "2.weight",
          "kind": "ternary",
          "shape": [
            256,
            256
          ],
          "numel": 65536,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.8806804663814732,
          "rmse": 0.020167138993422023,
          "bits": 107968,
          "bits_per_weight": 1.6474609375,
          "sparsity": 0.1342926025390625
        },
        {
          "name": "2.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "4.weight",
          "kind": "ternary",
          "shape": [
            16,
            256
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.8757802180907313,
          "rmse": 0.018156320110028726,
          "bits": 6888,
          "bits_per_weight": 1.681640625,
          "sparsity": 0.10595703125
        },
        {
          "name": "4.bias",
          "kind": "raw",
          "shape": [
            16
          ],
          "numel": 16,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_trained"
    },
    {
      "mode": "ternary",
      "config": {
        "mode": "ternary",
        "threshold": 0.1,
        "prune_ratio": 0.0
      },
      "label": "ternary t=0.1",
      "archive_bytes": 23487,
      "fp32_bytes": 297024,
      "ratio": 12.646314982756419,
      "bits_per_weight": 2.5303813833225597,
      "sparsity": 0.2563747829861111,
      "encoded_params": 73728,
      "total_params": 74256,
      "cosine": 0.9106183332542577,
      "rmse": 0.02295249014423132,
      "cosine_including_raw": 0.9127776349218585,
      "rmse_including_raw": 0.02287074266379273,
      "encoded_numel": 73728,
      "max_abs_error": 0.2099253088235855,
      "encode_seconds": 0.003726565999841114,
      "decode_seconds": 0.022589099000015267,
      "weights_per_second": 3287249.3055145675,
      "bit_budget": {
        "codes": 117048,
        "scales": 16896,
        "codebooks": 0,
        "code_length_tables": 72,
        "raw_tensors": 16896,
        "container": 36984,
        "total": 187896
      },
      "huffman": {
        "layers": [
          {
            "name": "0.weight",
            "symbols": 4096,
            "entropy_bits": 1.4603532791644462,
            "lower_bound_bits": 5981.607031457572,
            "upper_bound_bits": 10077.607031457572,
            "achieved_bits": 6433.0,
            "achieved_bits_per_symbol": 1.570556640625,
            "gap_to_entropy_percent": 7.546349437007982,
            "alphabet": 3
          },
          {
            "name": "2.weight",
            "symbols": 65536,
            "entropy_bits": 1.5614620902049445,
            "lower_bound_bits": 102331.97954367124,
            "upper_bound_bits": 167867.97954367124,
            "achieved_bits": 104036.0,
            "achieved_bits_per_symbol": 1.58746337890625,
            "gap_to_entropy_percent": 1.6651885988402615,
            "alphabet": 3
          },
          {
            "name": "4.weight",
            "symbols": 4096,
            "entropy_bits": 1.531635453570007,
            "lower_bound_bits": 6273.5788178227485,
            "upper_bound_bits": 10369.578817822749,
            "achieved_bits": 6562.0,
            "achieved_bits_per_symbol": 1.60205078125,
            "gap_to_entropy_percent": 4.597394733574878,
            "alphabet": 3
          }
        ],
        "code_length_histogram": {
          "1": 3,
          "2": 6
        },
        "total_symbols": 73728,
        "total_achieved_bits": 117031.0,
        "total_entropy_lower_bits": 114587.16539295157,
        "overhead_over_entropy_percent": 2.1327297858078964
      },
      "analytic": {
        "predicted_rmse": 0.02295249014423132,
        "least_squares_rmse": 0.021109631521369708,
        "numel": 73728,
        "layers": [
          {
            "name": "0.weight",
            "rmse_stored": 0.0582024446076869,
            "rmse_least_squares": 0.05518824520397513,
            "improvement_percent": 5.178819247248034
          },
          {
            "name": "2.weight",
            "rmse_stored": 0.019051040599896516,
            "rmse_least_squares": 0.017181341416790577,
            "improvement_percent": 9.81415777947634
          },
          {
            "name": "4.weight",
            "rmse_stored": 0.01697361315234022,
            "rmse_least_squares": 0.015880159906148415,
            "improvement_percent": 6.442077101545385
          }
        ]
      },
      "analytic_relative_gap": 0.0,
      "layers": [
        {
          "name": "0.weight",
          "kind": "ternary",
          "shape": [
            256,
            16
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.915301697913252,
          "rmse": 0.0582024446076869,
          "bits": 14656,
          "bits_per_weight": 3.578125,
          "sparsity": 0.150390625
        },
        {
          "name": "0.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "2.weight",
          "kind": "ternary",
          "shape": [
            256,
            256
          ],
          "numel": 65536,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9101855535505358,
          "rmse": 0.019051040599896516,
          "bits": 112256,
          "bits_per_weight": 1.712890625,
          "sparsity": 0.2658843994140625
        },
        {
          "name": "2.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "4.weight",
          "kind": "ternary",
          "shape": [
            16,
            256
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9030262932298156,
          "rmse": 0.01697361315234022,
          "bits": 7104,
          "bits_per_weight": 1.734375,
          "sparsity": 0.210205078125
        },
        {
          "name": "4.bias",
          "kind": "raw",
          "shape": [
            16
          ],
          "numel": 16,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_trained"
    },
    {
      "mode": "ternary",
      "config": {
        "mode": "ternary",
        "threshold": 0.2,
        "prune_ratio": 0.0
      },
      "label": "ternary t=0.2",
      "archive_bytes": 22591,
      "fp32_bytes": 297024,
      "ratio": 13.147890752954716,
      "bits_per_weight": 2.4338504632622278,
      "sparsity": 0.506103515625,
      "encoded_params": 73728,
      "total_params": 74256,
      "cosine": 0.9140847723147971,
      "rmse": 0.025334380256373863,
      "cosine_including_raw": 0.9140368814787014,
      "rmse_including_raw": 0.025244149220399505,
      "encoded_numel": 73728,
      "max_abs_error": 0.2099253088235855,
      "encode_seconds": 0.0038627890000952902,
      "decode_seconds": 0.022527724999918064,
      "weights_per_second": 3296205.00961682,
      "bit_budget": {
        "codes": 109984,
        "scales": 16896,
        "codebooks": 0,
        "code_length_tables": 72,
        "raw_tensors": 16896,
        "container": 36880,
        "total": 180728
      },
      "huffman": {
        "layers": [
          {
            "name": "0.weight",
            "symbols": 4096,
            "entropy_bits": 1.5829482946897084,
            "lower_bound_bits": 6483.756215049046,
            "upper_bound_bits": 10579.756215049045,
            "achieved_bits": 6759.0,
            "achieved_bits_per_symbol": 1.650146484375,
            "gap_to_entropy_percent": 4.245128530775144,
            "alphabet": 3
          },
          {
            "name": "2.weight",
            "symbols": 65536,
            "entropy_bits": 1.4621941525410505,
            "lower_bound_bits": 95826.35598093028,
            "upper_bound_bits": 161362.35598093027,
            "achieved_bits": 96751.0,
            "achieved_bits_per_symbol": 1.4763031005859375,
            "gap_to_entropy_percent": 0.9649161857451016,
            "alphabet": 3
          },
          {
            "name": "4.weight",
            "symbols": 4096,
            "entropy_bits": 1.5605531100609316,
            "lower_bound_bits": 6392.025538809576,
            "upper_bound_bits": 10488.025538809576,
            "achieved_bits": 6465.0,
            "achieved_bits_per_symbol": 1.578369140625,
            "gap_to_entropy_percent": 1.1416484609980904,
            "alphabet": 3
          }
        ],
        "code_length_histogram": {
          "1": 3,
          "2": 6
        },
        "total_symbols": 73728,
        "total_achieved_bits": 109975.0,
        "total_entropy_lower_bits": 108702.1377347889,
        "overhead_over_entropy_percent": 1.1709634159326354
      },
      "analytic": {
        "predicted_rmse": 0.025334380256373863,
        "least_squares_rmse": 0.02022823686568704,
        "numel": 73728,
        "layers": [
          {
            "name": "0.weight",
            "rmse_stored": 0.05704761636867992,
            "rmse_least_squares": 0.04744064828887546,
            "improvement_percent": 16.84026203254102
          },
          {
            "name": "2.weight",
            "rmse_stored": 0.02232807047392202,
            "rmse_least_squares": 0.017507419457518922,
            "improvement_percent": 21.590092265399107
          },
          {
            "name": "4.weight",
            "rmse_stored": 0.017939915907798854,
            "rmse_least_squares": 0.014508525543457081,
            "improvement_percent": 19.127126247286796
          }
        ]
      },
      "analytic_relative_gap": 0.0,
      "layers": [
        {
          "name": "0.weight",
          "kind": "ternary",
          "shape": [
            256,
            16
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9359160538072293,
          "rmse": 0.05704761636867992,
          "bits": 14976,
          "bits_per_weight": 3.65625,
          "sparsity": 0.30908203125
        },
        {
          "name": "0.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "2.weight",
          "kind": "ternary",
          "shape": [
            256,
            256
          ],
          "numel": 65536,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9063208777792823,
          "rmse": 0.02232807047392202,
          "bits": 104968,
          "bits_per_weight": 1.6016845703125,
          "sparsity": 0.5236968994140625
        },
        {
          "name": "2.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "4.weight",
          "kind": "ternary",
          "shape": [
            16,
            256
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9197798925231778,
          "rmse": 0.017939915907798854,
          "bits": 7008,
          "bits_per_weight": 1.7109375,
          "sparsity": 0.421630859375
        },
        {
          "name": "4.bias",
          "kind": "raw",
          "shape": [
            16
          ],
          "numel": 16,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_trained"
    },
    {
      "mode": "ternary",
      "config": {
        "mode": "ternary",
        "threshold": 0.3,
        "prune_ratio": 0.0
      },
      "label": "ternary t=0.3",
      "archive_bytes": 20671,
      "fp32_bytes": 297024,
      "ratio": 14.36911615306468,
      "bits_per_weight": 2.226998491704374,
      "sparsity": 0.7203640407986112,
      "encoded_params": 73728,
      "total_params": 74256,
      "cosine": 0.8473249297837047,
      "rmse": 0.03229356275990415,
      "cosine_including_raw": 0.846137460792473,
      "rmse_including_raw": 0.032178544977434935,
      "encoded_numel": 73728,
      "max_abs_error": 0.2099253088235855,
      "encode_seconds": 0.0034051600000566395,
      "decode_seconds": 0.02253697700007251,
      "weights_per_second": 3294851.833933233,
      "bit_budget": {
        "codes": 94352,
        "scales": 16896,
        "codebooks": 0,
        "code_length_tables": 72,
        "raw_tensors": 16896,
        "container": 37152,
        "total": 165368
      },
      "huffman": {
        "layers": [
          {
            "name": "0.weight",
            "symbols": 4096,
            "entropy_bits": 1.5289172810319118,
            "lower_bound_bits": 6262.445183106711,
            "upper_bound_bits": 10358.44518310671,
            "achieved_bits": 6276.0,
            "achieved_bits_per_symbol": 1.5322265625,
            "gap_to_entropy_percent": 0.21644607652382408,
            "alphabet": 3
          },
          {
            "name": "2.weight",
            "symbols": 65536,
            "entropy_bits": 1.0641320624464434,
            "lower_bound_bits": 69738.95884449012,
            "upper_bound_bits": 135274.95884449012,
            "achieved_bits": 82447.0,
            "achieved_bits_per_symbol": 1.2580413818359375,
            "gap_to_entropy_percent": 18.22229836245097,
            "alphabet": 3
          },
          {
            "name": "4.weight",
            "symbols": 4096,
            "entropy_bits": 1.3251745418022434,
            "lower_bound_bits": 5427.914923221989,
            "upper_bound_bits": 9523.91492322199,
            "achieved_bits": 5622.0,
            "achieved_bits_per_symbol": 1.37255859375,
            "gap_to_entropy_percent": 3.5756838403576685,
            "alphabet": 3
          }
        ],
        "code_length_histogram": {
          "1": 3,
          "2": 6
        },
        "total_symbols": 73728,
        "total_achieved_bits": 94345.0,
        "total_entropy_lower_bits": 81429.31895081882,
        "overhead_over_entropy_percent": 15.861217084453227
      },
      "analytic": {
        "predicted_rmse": 0.03229356275990415,
        "least_squares_rmse": 0.0266714983268746,
        "numel": 73728,
        "layers": [
          {
            "name": "0.weight",
            "rmse_stored": 0.0674373874717356,
            "rmse_least_squares": 0.05340837433978916,
            "improvement_percent": 20.803019894307575
          },
          {
            "name": "2.weight",
            "rmse_stored": 0.02927447039389349,
            "rmse_least_squares": 0.024518592807354966,
            "improvement_percent": 16.245819386473258
          },
          {
            "name": "4.weight",
            "rmse_stored": 0.022627868317662756,
            "rmse_least_squares": 0.018264776821615748,
            "improvement_percent": 19.281937806935556
          }
        ]
      },
      "analytic_relative_gap": 0.0,
      "layers": [
        {
          "name": "0.weight",
          "kind": "ternary",
          "shape": [
            256,
            16
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9191534523676097,
          "rmse": 0.0674373874717356,
          "bits": 14496,
          "bits_per_weight": 3.5390625,
          "sparsity": 0.4677734375
        },
        {
          "name": "0.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "2.weight",
          "kind": "ternary",
          "shape": [
            256,
            256
          ],
          "numel": 65536,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.8068051065726499,
          "rmse": 0.02927447039389349,
          "bits": 90664,
          "bits_per_weight": 1.3834228515625,
          "sparsity": 0.7419586181640625
        },
        {
          "name": "2.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "4.weight",
          "kind": "ternary",
          "shape": [
            16,
            256
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.8694333200396304,
          "rmse": 0.022627868317662756,
          "bits": 6160,
          "bits_per_weight": 1.50390625,
          "sparsity": 0.62744140625
        },
        {
          "name": "4.bias",
          "kind": "raw",
          "shape": [
            16
          ],
          "numel": 16,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_trained"
    },
    {
      "mode": "ternary",
      "config": {
        "mode": "ternary",
        "threshold": 0.5,
        "prune_ratio": 0.0
      },
      "label": "ternary t=0.5",
      "archive_bytes": 18367,
      "fp32_bytes": 297024,
      "ratio": 16.171612130451354,
      "bits_per_weight": 1.9787761258349494,
      "sparsity": 0.9631618923611112,
      "encoded_params": 73728,
      "total_params": 74256,
      "cosine": 0.5123078300103795,
      "rmse": 0.04640387743316997,
      "cosine_including_raw": 0.5153427398810477,
      "rmse_including_raw": 0.04623860539673625,
      "encoded_numel": 73728,
      "max_abs_error": 0.24544528126716614,
      "encode_seconds": 0.002758932000006098,
      "decode_seconds": 0.02319244799991793,
      "weights_per_second": 3201731.874111037,
      "bit_budget": {
        "codes": 76456,
        "scales": 16896,
        "codebooks": 0,
        "code_length_tables": 72,
        "raw_tensors": 16896,
        "container": 36616,
        "total": 146936
      },
      "huffman": {
        "layers": [
          {
            "name": "0.weight",
            "symbols": 4096,
            "entropy_bits": 0.9210324287354964,
            "lower_bound_bits": 3772.5488281005933,
            "upper_bound_bits": 7868.548828100593,
            "achieved_bits": 4915.0,
            "achieved_bits_per_symbol": 1.199951171875,
            "gap_to_entropy_percent": 30.283270646880123,
            "alphabet": 3
          },
          {
            "name": "2.weight",
            "symbols": 65536,
            "entropy_bits": 0.17925323571825746,
            "lower_bound_bits": 11747.540056031721,
            "upper_bound_bits": 77283.54005603172,
            "achieved_bits": 67042.0,
            "achieved_bits_per_symbol": 1.022979736328125,
            "gap_to_entropy_percent": 470.68969060954674,
            "alphabet": 3
          },
          {
            "name": "4.weight",
            "symbols": 4096,
            "entropy_bits": 0.5498918968802377,
            "lower_bound_bits": 2252.3572096214534,
            "upper_bound_bits": 6348.357209621454,
            "achieved_bits": 4487.0,
            "achieved_bits_per_symbol": 1.095458984375,
            "gap_to_entropy_percent": 99.21351643659204,
            "alphabet": 3
          }
        ],
        "code_length_histogram": {
          "1": 3,
          "2": 6
        },
        "total_symbols": 73728,
        "total_achieved_bits": 76444.0,
        "total_entropy_lower_bits": 17772.446093753766,
        "overhead_over_entropy_percent": 330.12649804500865
      },
      "analytic": {
        "predicted_rmse": 0.04640387743316997,
        "least_squares_rmse": 0.04431439764027895,
        "numel": 73728,
        "layers": [
          {
            "name": "0.weight",
            "rmse_stored": 0.10973155640540559,
            "rmse_least_squares": 0.10020246352383679,
            "improvement_percent": 8.684004122171906
          },
          {
            "name": "2.weight",
            "rmse_stored": 0.04005586906869984,
            "rmse_least_squares": 0.03905942129648905,
            "improvement_percent": 2.4876448704727383
          },
          {
            "name": "4.weight",
            "rmse_stored": 0.03236016554738245,
            "rmse_least_squares": 0.02995057794871225,
            "improvement_percent": 7.446153497397989
          }
        ]
      },
      "analytic_relative_gap": 0.0,
      "layers": [
        {
          "name": "0.weight",
          "kind": "ternary",
          "shape": [
            256,
            16
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.6922587983861272,
          "rmse": 0.10973155640540559,
          "bits": 13136,
          "bits_per_weight": 3.20703125,
          "sparsity": 0.800048828125
        },
        {
          "name": "0.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "2.weight",
          "kind": "ternary",
          "shape": [
            256,
            256
          ],
          "numel": 65536,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.3406137866634733,
          "rmse": 0.04005586906869984,
          "bits": 75264,
          "bits_per_weight": 1.1484375,
          "sparsity": 0.977020263671875
        },
        {
          "name": "2.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "4.weight",
          "kind": "ternary",
          "shape": [
            16,
            256
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.5884197866329653,
          "rmse": 0.03236016554738245,
          "bits": 5024,
          "bits_per_weight": 1.2265625,
          "sparsity": 0.904541015625
        },
        {
          "name": "4.bias",
          "kind": "raw",
          "shape": [
            16
          ],
          "numel": 16,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_trained"
    },
    {
      "mode": "ternary",
      "config": {
        "mode": "ternary",
        "threshold": 0.7,
        "prune_ratio": 0.0
      },
      "label": "ternary t=0.7",
      "archive_bytes": 18175,
      "fp32_bytes": 297024,
      "ratio": 16.34244841815681,
      "bits_per_weight": 1.958090928679164,
      "sparsity": 0.9976671006944444,
      "encoded_params": 73728,
      "total_params": 74256,
      "cosine": 0.18406606563211048,
      "rmse": 0.05129186909928693,
      "cosine_including_raw": 0.23075046303541968,
      "rmse_including_raw": 0.051109186300420044,
      "encoded_numel": 73728,
      "max_abs_error": 0.29995617270469666,
      "encode_seconds": 0.0023431609999988723,
      "decode_seconds": 0.022496290000162844,
      "weights_per_second": 3300810.9336900655,
      "bit_budget": {
        "codes": 73912,
        "scales": 16896,
        "codebooks": 0,
        "code_length_tables": 72,
        "raw_tensors": 16896,
        "container": 37624,
        "total": 145400
      },
      "huffman": {
        "layers": [
          {
            "name": "0.weight",
            "symbols": 4096,
            "entropy_bits": 0.1741541902417144,
            "lower_bound_bits": 713.3355632300622,
            "upper_bound_bits": 4809.335563230063,
            "achieved_bits": 4186.0,
            "achieved_bits_per_symbol": 1.02197265625,
            "gap_to_entropy_percent": 486.8205954915986,
            "alphabet": 3
          },
          {
            "name": "2.weight",
            "symbols": 65536,
            "entropy_bits": 0.009807973944116876,
            "lower_bound_bits": 642.7753804016436,
            "upper_bound_bits": 66178.77538040164,
            "achieved_bits": 65588.0,
            "achieved_bits_per_symbol": 1.00079345703125,
            "gap_to_entropy_percent": 10103.875568323228,
            "alphabet": 3
          },
          {
            "name": "4.weight",
            "symbols": 4096,
            "entropy_bits": 0.06959076259685118,
            "lower_bound_bits": 285.04376359670243,
            "upper_bound_bits": 4381.043763596703,
            "achieved_bits": 4126.0,
            "achieved_bits_per_symbol": 1.00732421875,
            "gap_to_entropy_percent": 1347.497025698033,
            "alphabet": 3
          }
        ],
        "code_length_histogram": {
          "1": 3,
          "2": 6
        },
        "total_symbols": 73728,
        "total_achieved_bits": 73900.0,
        "total_entropy_lower_bits": 1641.1547072284084,
        "overhead_over_entropy_percent": 4402.927096056821
      },
      "analytic": {
        "predicted_rmse": 0.05129186909928693,
        "least_squares_rmse": 0.05095001966079068,
        "numel": 73728,
        "layers": [
          {
            "name": "0.weight",
            "rmse_stored": 0.1360256099840597,
            "rmse_least_squares": 0.13426473432949426,
            "improvement_percent": 1.2945177417486131
          },
          {
            "name": "2.weight",
            "rmse_stored": 0.04146923206876925,
            "rmse_least_squares": 0.04137536129757368,
            "improvement_percent": 0.22636245358944596
          },
          {
            "name": "4.weight",
            "rmse_stored": 0.03656888208655519,
            "rmse_least_squares": 0.036173661926648,
            "improvement_percent": 1.0807553782249735
          }
        ]
      },
      "analytic_relative_gap": 0.0,
      "layers": [
        {
          "name": "0.weight",
          "kind": "ternary",
          "shape": [
            256,
            16
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.26604496075512885,
          "rmse": 0.1360256099840597,
          "bits": 12408,
          "bits_per_weight": 3.029296875,
          "sparsity": 0.97802734375
        },
        {
          "name": "0.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "2.weight",
          "kind": "ternary",
          "shape": [
            256,
            256
          ],
          "numel": 65536,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.09143355173437774,
          "rmse": 0.04146923206876925,
          "bits": 73808,
          "bits_per_weight": 1.126220703125,
          "sparsity": 0.99920654296875
        },
        {
          "name": "2.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "4.weight",
          "kind": "ternary",
          "shape": [
            16,
            256
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.21560152164602042,
          "rmse": 0.03656888208655519,
          "bits": 4664,
          "bits_per_weight": 1.138671875,
          "sparsity": 0.99267578125
        },
        {
          "name": "4.bias",
          "kind": "raw",
          "shape": [
            16
          ],
          "numel": 16,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_trained"
    },
    {
      "mode": "ternary",
      "config": {
        "mode": "ternary",
        "threshold": 0.1,
        "prune_ratio": 0.25
      },
      "label": "ternary t=0.1 prune=25%",
      "archive_bytes": 23295,
      "fp32_bytes": 297024,
      "ratio": 12.750547327752736,
      "bits_per_weight": 2.5096961861667744,
      "sparsity": 0.4218343098958333,
      "encoded_params": 73728,
      "total_params": 74256,
      "cosine": 0.7998144221478675,
      "rmse": 0.03190366528642539,
      "cosine_including_raw": 0.8059475965767475,
      "rmse_including_raw": 0.03179003759698209,
      "encoded_numel": 73728,
      "max_abs_error": 0.2943715751171112,
      "encode_seconds": 0.0033542129999659664,
      "decode_seconds": 0.022693483000011838,
      "weights_per_second": 3272128.830993518,
      "bit_budget": {
        "codes": 115600,
        "scales": 16896,
        "codebooks": 0,
        "code_length_tables": 72,
        "raw_tensors": 16896,
        "container": 36896,
        "total": 186360
      },
      "huffman": {
        "layers": [
          {
            "name": "0.weight",
            "symbols": 4096,
            "entropy_bits": 1.5817884822287311,
            "lower_bound_bits": 6479.005623208883,
            "upper_bound_bits": 10575.005623208883,
            "achieved_bits": 6701.0,
            "achieved_bits_per_symbol": 1.635986328125,
            "gap_to_entropy_percent": 3.426364934703807,
            "alphabet": 3
          },
          {
            "name": "2.weight",
            "symbols": 65536,
            "entropy_bits": 1.544129030098431,
            "lower_bound_bits": 101196.04011653077,
            "upper_bound_bits": 166732.04011653078,
            "achieved_bits": 102323.0,
            "achieved_bits_per_symbol": 1.5613250732421875,
            "gap_to_entropy_percent": 1.1136402987424132,
            "alphabet": 3
          },
          {
            "name": "4.weight",
            "symbols": 4096,
            "entropy_bits": 1.531635453570007,
            "lower_bound_bits": 6273.5788178227485,
            "upper_bound_bits": 10369.578817822749,
            "achieved_bits": 6562.0,
            "achieved_bits_per_symbol": 1.60205078125,
            "gap_to_entropy_percent": 4.597394733574878,
            "alphabet": 3
          }
        ],
        "code_length_histogram": {
          "1": 3,
          "2": 6
        },
        "total_symbols": 73728,
        "total_achieved_bits": 115586.0,
        "total_entropy_lower_bits": 113948.6245575624,
        "overhead_over_entropy_percent": 1.4369418225056885
      },
      "analytic": {
        "predicted_rmse": 0.03190366528642539,
        "least_squares_rmse": 0.0309714945917407,
        "numel": 73728,
        "layers": [
          {
            "name": "0.weight",
            "rmse_stored": 0.08374511439817287,
            "rmse_least_squares": 0.08212281508043104,
            "improvement_percent": 1.9371868190763641
          },
          {
            "name": "2.weight",
            "rmse_stored": 0.026243858481248054,
            "rmse_least_squares": 0.025335087274189164,
            "improvement_percent": 3.462795715455602
          },
          {
            "name": "4.weight",
            "rmse_stored": 0.01697361315234022,
            "rmse_least_squares": 0.015880159906148415,
            "improvement_percent": 6.442077101545385
          }
        ]
      },
      "analytic_relative_gap": 0.0,
      "layers": [
        {
          "name": "0.weight",
          "kind": "ternary",
          "shape": [
            256,
            16
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.805087389122126,
          "rmse": 0.08374511439817287,
          "bits": 14920,
          "bits_per_weight": 3.642578125,
          "sparsity": 0.364013671875
        },
        {
          "name": "0.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "2.weight",
          "kind": "ternary",
          "shape": [
            256,
            256
          ],
          "numel": 65536,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.7923266583809623,
          "rmse": 0.026243858481248054,
          "bits": 110544,
          "bits_per_weight": 1.686767578125,
          "sparsity": 0.4386749267578125
        },
        {
          "name": "2.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "4.weight",
          "kind": "ternary",
          "shape": [
            16,
            256
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9030262932298156,
          "rmse": 0.01697361315234022,
          "bits": 7104,
          "bits_per_weight": 1.734375,
          "sparsity": 0.210205078125
        },
        {
          "name": "4.bias",
          "kind": "raw",
          "shape": [
            16
          ],
          "numel": 16,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_trained"
    },
    {
      "mode": "ternary",
      "config": {
        "mode": "ternary",
        "threshold": 0.1,
        "prune_ratio": 0.5
      },
      "label": "ternary t=0.1 prune=50%",
      "archive_bytes": 21567,
      "fp32_bytes": 297024,
      "ratio": 13.772151898734178,
      "bits_per_weight": 2.323529411764706,
      "sparsity": 0.6219618055555556,
      "encoded_params": 73728,
      "total_params": 74256,
      "cosine": 0.6569170100362974,
      "rmse": 0.03950803505618777,
      "cosine_including_raw": 0.6691911826253065,
      "rmse_including_raw": 0.03936732111269661,
      "encoded_numel": 73728,
      "max_abs_error": 0.31032949686050415,
      "encode_seconds": 0.003064405000031911,
      "decode_seconds": 0.02325677099997847,
      "weights_per_second": 3192876.60355209,
      "bit_budget": {
        "codes": 101616,
        "scales": 16896,
        "codebooks": 0,
        "code_length_tables": 72,
        "raw_tensors": 16896,
        "container": 37056,
        "total": 172536
      },
      "huffman": {
        "layers": [
          {
            "name": "0.weight",
            "symbols": 4096,
            "entropy_bits": 1.4096397478124232,
            "lower_bound_bits": 5773.884407039685,
            "upper_bound_bits": 9869.884407039684,
            "achieved_bits": 5841.0,
            "achieved_bits_per_symbol": 1.426025390625,
            "gap_to_entropy_percent": 1.162399317840257,
            "alphabet": 3
          },
          {
            "name": "2.weight",
            "symbols": 65536,
            "entropy_bits": 1.3231132452783025,
            "lower_bound_bits": 86711.54964255884,
            "upper_bound_bits": 152247.54964255885,
            "achieved_bits": 90050.0,
            "achieved_bits_per_symbol": 1.374053955078125,
            "gap_to_entropy_percent": 3.8500642315849154,
            "alphabet": 3
          },
          {
            "name": "4.weight",
            "symbols": 4096,
            "entropy_bits": 1.3606260407301014,
            "lower_bound_bits": 5573.124262830495,
            "upper_bound_bits": 9669.124262830495,
            "achieved_bits": 5709.0,
            "achieved_bits_per_symbol": 1.393798828125,
            "gap_to_entropy_percent": 2.438053249157157,
            "alphabet": 3
          }
        ],
        "code_length_histogram": {
          "1": 3,
          "2": 6
        },
        "total_symbols": 73728,
        "total_achieved_bits": 101600.0,
        "total_entropy_lower_bits": 98058.55831242901,
        "overhead_over_entropy_percent": 3.611557979760871
      },
      "analytic": {
        "predicted_rmse": 0.03950803505618777,
        "least_squares_rmse": 0.03901287984462819,
        "numel": 73728,
        "layers": [
          {
            "name": "0.weight",
            "rmse_stored": 0.10423173794646698,
            "rmse_least_squares": 0.10340168445636487,
            "improvement_percent": 0.7963538807425619
          },
          {
            "name": "2.weight",
            "rmse_stored": 0.032024504552332834,
            "rmse_least_squares": 0.031524297658553406,
            "improvement_percent": 1.5619504525417938
          },
          {
            "name": "4.weight",
            "rmse_stored": 0.028680473279187057,
            "rmse_least_squares": 0.028349187883081772,
            "improvement_percent": 1.1550904090055325
          }
        ]
      },
      "analytic_relative_gap": 0.0,
      "layers": [
        {
          "name": "0.weight",
          "kind": "ternary",
          "shape": [
            256,
            16
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.6680894230213394,
          "rmse": 0.10423173794646698,
          "bits": 14064,
          "bits_per_weight": 3.43359375,
          "sparsity": 0.573974609375
        },
        {
          "name": "0.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "2.weight",
          "kind": "ternary",
          "shape": [
            256,
            256
          ],
          "numel": 65536,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.6512100027853752,
          "rmse": 0.032024504552332834,
          "bits": 98272,
          "bits_per_weight": 1.49951171875,
          "sparsity": 0.625946044921875
        },
        {
          "name": "2.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "4.weight",
          "kind": "ternary",
          "shape": [
            16,
            256
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.6433913800205019,
          "rmse": 0.028680473279187057,
          "bits": 6248,
          "bits_per_weight": 1.525390625,
          "sparsity": 0.606201171875
        },
        {
          "name": "4.bias",
          "kind": "raw",
          "shape": [
            16
          ],
          "numel": 16,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_trained"
    },
    {
      "mode": "ternary",
      "config": {
        "mode": "ternary",
        "threshold": 0.1,
        "prune_ratio": 0.75
      },
      "label": "ternary t=0.1 prune=75%",
      "archive_bytes": 19903,
      "fp32_bytes": 297024,
      "ratio": 14.923579359895493,
      "bits_per_weight": 2.1442577030812324,
      "sparsity": 0.7998182508680556,
      "encoded_params": 73728,
      "total_params": 74256,
      "cosine": 0.4754337025187964,
      "rmse": 0.045785869237166724,
      "cosine_including_raw": 0.4988010131892876,
      "rmse_including_raw": 0.04562279720351606,
      "encoded_numel": 73728,
      "max_abs_error": 0.33203601837158203,
      "encode_seconds": 0.0027993989999686164,
      "decode_seconds": 0.02270415199996023,
      "weights_per_second": 3270591.2116924725,
      "bit_budget": {
        "codes": 88496,
        "scales": 16896,
        "codebooks": 0,
        "code_length_tables": 72,
        "raw_tensors": 16896,
        "container": 36864,
        "total": 159224
      },
      "huffman": {
        "layers": [
          {
            "name": "0.weight",
            "symbols": 4096,
            "entropy_bits": 0.9751036149446477,
            "lower_bound_bits": 3994.024406813277,
            "upper_bound_bits": 8090.024406813277,
            "achieved_bits": 4991.0,
            "achieved_bits_per_symbol": 1.218505859375,
            "gap_to_entropy_percent": 24.96168004096355,
            "alphabet": 3
          },
          {
            "name": "2.weight",
            "symbols": 65536,
            "entropy_bits": 0.8794473784763418,
            "lower_bound_bits": 57635.463395825536,
            "upper_bound_bits": 123171.46339582553,
            "achieved_bits": 77787.0,
            "achieved_bits_per_symbol": 1.1869354248046875,
            "gap_to_entropy_percent": 34.9637799661276,
            "alphabet": 3
          },
          {
            "name": "4.weight",
            "symbols": 4096,
            "entropy_bits": 1.3606260407301014,
            "lower_bound_bits": 5573.124262830495,
            "upper_bound_bits": 9669.124262830495,
            "achieved_bits": 5709.0,
            "achieved_bits_per_symbol": 1.393798828125,
            "gap_to_entropy_percent": 2.438053249157157,
            "alphabet": 3
          }
        ],
        "code_length_histogram": {
          "1": 3,
          "2": 6
        },
        "total_symbols": 73728,
        "total_achieved_bits": 88487.0,
        "total_entropy_lower_bits": 67202.61206546931,
        "overhead_over_entropy_percent": 31.671965241165445
      },
      "analytic": {
        "predicted_rmse": 0.045785869237166724,
        "least_squares_rmse": 0.045573633457469565,
        "numel": 73728,
        "layers": [
          {
            "name": "0.weight",
            "rmse_stored": 0.12245321579610356,
            "rmse_least_squares": 0.12216349816345674,
            "improvement_percent": 0.23659454818175663
          },
          {
            "name": "2.weight",
            "rmse_stored": 0.03701086427162931,
            "rmse_least_squares": 0.0367913139036589,
            "improvement_percent": 0.5932051906680447
          },
          {
            "name": "4.weight",
            "rmse_stored": 0.028680473279187057,
            "rmse_least_squares": 0.028349187883081772,
            "improvement_percent": 1.1550904090055325
          }
        ]
      },
      "analytic_relative_gap": 0.0,
      "layers": [
        {
          "name": "0.weight",
          "kind": "ternary",
          "shape": [
            256,
            16
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.47908894144704806,
          "rmse": 0.12245321579610356,
          "bits": 13208,
          "bits_per_weight": 3.224609375,
          "sparsity": 0.781494140625
        },
        {
          "name": "0.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "2.weight",
          "kind": "ternary",
          "shape": [
            256,
            256
          ],
          "numel": 65536,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.4645288246589538,
          "rmse": 0.03701086427162931,
          "bits": 86008,
          "bits_per_weight": 1.3123779296875,
          "sparsity": 0.8130645751953125
        },
        {
          "name": "2.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "4.weight",
          "kind": "ternary",
          "shape": [
            16,
            256
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.6433913800205019,
          "rmse": 0.028680473279187057,
          "bits": 6248,
          "bits_per_weight": 1.525390625,
          "sparsity": 0.606201171875
        },
        {
          "name": "4.bias",
          "kind": "raw",
          "shape": [
            16
          ],
          "numel": 16,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_trained"
    },
    {
      "mode": "codebook",
      "config": {
        "mode": "codebook",
        "codebook_size": 4
      },
      "label": "codebook k=4",
      "archive_bytes": 25279,
      "fp32_bytes": 297024,
      "ratio": 11.749831876260927,
      "bits_per_weight": 2.7234432234432235,
      "sparsity": 0.0,
      "encoded_params": 73728,
      "total_params": 74256,
      "cosine": 0.9569980542262432,
      "rmse": 0.015042814932101994,
      "cosine_including_raw": 0.9583667163554996,
      "rmse_including_raw": 0.01498923814849795,
      "encoded_numel": 73728,
      "max_abs_error": 0.14992432296276093,
      "encode_seconds": 0.018130657000028805,
      "decode_seconds": 0.023904232999939268,
      "weights_per_second": 3106395.4237807444,
      "bit_budget": {
        "codes": 147456,
        "scales": 0,
        "codebooks": 384,
        "code_length_tables": 96,
        "raw_tensors": 16896,
        "container": 37400,
        "total": 202232
      },
      "huffman": {
        "layers": [
          {
            "name": "0.weight",
            "symbols": 4096,
            "entropy_bits": 1.9965663018850404,
            "lower_bound_bits": 8177.935572521125,
            "upper_bound_bits": 12273.935572521124,
            "achieved_bits": 8192.0,
            "achieved_bits_per_symbol": 2.0,
            "gap_to_entropy_percent": 0.1719801697403156,
            "alphabet": 4
          },
          {
            "name": "2.weight",
            "symbols": 65536,
            "entropy_bits": 1.976434093642896,
            "lower_bound_bits": 129527.58476098083,
            "upper_bound_bits": 195063.58476098083,
            "achieved_bits": 131072.0,
            "achieved_bits_per_symbol": 2.0,
            "gap_to_entropy_percent": 1.1923446591466158,
            "alphabet": 4
          },
          {
            "name": "4.weight",
            "symbols": 4096,
            "entropy_bits": 1.978268053342783,
            "lower_bound_bits": 8102.985946492039,
            "upper_bound_bits": 12198.98594649204,
            "achieved_bits": 8192.0,
            "achieved_bits_per_symbol": 2.0,
            "gap_to_entropy_percent": 1.0985339737198618,
            "alphabet": 4
          }
        ],
        "code_length_histogram": {
          "2": 12
        },
        "total_symbols": 73728,
        "total_achieved_bits": 147456.0,
        "total_entropy_lower_bits": 145808.50627999398,
        "overhead_over_entropy_percent": 1.129902337002453
      },
      "analytic": null,
      "analytic_relative_gap": null,
      "layers": [
        {
          "name": "0.weight",
          "kind": "codebook",
          "shape": [
            256,
            16
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9637300676105489,
          "rmse": 0.037177250467236356,
          "bits": 8352,
          "bits_per_weight": 2.0390625,
          "sparsity": 0.0
        },
        {
          "name": "0.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "2.weight",
          "kind": "codebook",
          "shape": [
            256,
            256
          ],
          "numel": 65536,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9525162823585139,
          "rmse": 0.012651518130158254,
          "bits": 131232,
          "bits_per_weight": 2.00244140625,
          "sparsity": 0.0
        },
        {
          "name": "2.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "4.weight",
          "kind": "codebook",
          "shape": [
            16,
            256
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9514527316994313,
          "rmse": 0.011403093054048062,
          "bits": 8352,
          "bits_per_weight": 2.0390625,
          "sparsity": 0.0
        },
        {
          "name": "4.bias",
          "kind": "raw",
          "shape": [
            16
          ],
          "numel": 16,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_trained"
    },
    {
      "mode": "codebook",
      "config": {
        "mode": "codebook",
        "codebook_size": 8
      },
      "label": "codebook k=8",
      "archive_bytes": 34367,
      "fp32_bytes": 297024,
      "ratio": 8.642709576046789,
      "bits_per_weight": 3.702542555483732,
      "sparsity": 0.0,
      "encoded_params": 73728,
      "total_params": 74256,
      "cosine": 0.9877293820832597,
      "rmse": 0.008099221850865496,
      "cosine_including_raw": 0.9881310636539649,
      "rmse_including_raw": 0.008070375581544857,
      "encoded_numel": 73728,
      "max_abs_error": 0.11262330412864685,
      "encode_seconds": 0.023927610999862736,
      "decode_seconds": 0.02421937799999796,
      "weights_per_second": 3065974.691835862,
      "bit_budget": {
        "codes": 220432,
        "scales": 0,
        "codebooks": 768,
        "code_length_tables": 192,
        "raw_tensors": 16896,
        "container": 36648,
        "total": 274936
      },
      "huffman": {
        "layers": [
          {
            "name": "0.weight",
            "symbols": 4096,
            "entropy_bits": 2.989538898574278,
            "lower_bound_bits": 12245.151328560243,
            "upper_bound_bits": 16341.151328560243,
            "achieved_bits": 12288.0,
            "achieved_bits_per_symbol": 3.0,
            "gap_to_entropy_percent": 0.34992357619800796,
            "alphabet": 8
          },
          {
            "name": "2.weight",
            "symbols": 65536,
            "entropy_bits": 2.9473294107537096,
            "lower_bound_bits": 193156.1802631551,
            "upper_bound_bits": 258692.1802631551,
            "achieved_bits": 195935.0,
            "achieved_bits_per_symbol": 2.9897308349609375,
            "gap_to_entropy_percent": 1.4386387911891063,
            "alphabet": 8
          },
          {
            "name": "4.weight",
            "symbols": 4096,
            "entropy_bits": 2.9353597073300737,
            "lower_bound_bits": 12023.233361223982,
            "upper_bound_bits": 16119.233361223982,
            "achieved_bits": 12204.0,
            "achieved_bits_per_symbol": 2.9794921875,
            "gap_to_entropy_percent": 1.503477752989535,
            "alphabet": 8
          }
        ],
        "code_length_histogram": {
          "2": 2,
          "3": 18,
          "4": 4
        },
        "total_symbols": 73728,
        "total_achieved_bits": 220427.0,
        "total_entropy_lower_bits": 217424.56495293934,
        "overhead_over_entropy_percent": 1.3809088442745754
      },
      "analytic": null,
      "analytic_relative_gap": null,
      "layers": [
        {
          "name": "0.weight",
          "kind": "codebook",
          "shape": [
            256,
            16
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9900686889259984,
          "rmse": 0.019584106631888098,
          "bits": 12608,
          "bits_per_weight": 3.078125,
          "sparsity": 0.0
        },
        {
          "name": "0.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "2.weight",
          "kind": "codebook",
          "shape": [
            256,
            256
          ],
          "numel": 65536,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9861392876786788,
          "rmse": 0.0068953194722454715,
          "bits": 196256,
          "bits_per_weight": 2.99462890625,
          "sparsity": 0.0
        },
        {
          "name": "2.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "4.weight",
          "kind": "codebook",
          "shape": [
            16,
            256
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.986621983304771,
          "rmse": 0.006040610900667582,
          "bits": 12528,
          "bits_per_weight": 3.05859375,
          "sparsity": 0.0
        },
        {
          "name": "4.bias",
          "kind": "raw",
          "shape": [
            16
          ],
          "numel": 16,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_trained"
    },
    {
      "mode": "codebook",
      "config": {
        "mode": "codebook",
        "codebook_size": 16
      },
      "label": "codebook k=16",
      "archive_bytes": 43391,
      "fp32_bytes": 297024,
      "ratio": 6.845290498029545,
      "bits_per_weight": 4.674746821805646,
      "sparsity": 0.0,
      "encoded_params": 73728,
      "total_params": 74256,
      "cosine": 0.9963118429222838,
      "rmse": 0.004454586612951667,
      "cosine_including_raw": 0.9964201904715793,
      "rmse_including_raw": 0.0044387210888247874,
      "encoded_numel": 73728,
      "max_abs_error": 0.09123055636882782,
      "encode_seconds": 0.0328481940000529,
      "decode_seconds": 0.023850571000139098,
      "weights_per_second": 3113384.581005081,
      "bit_budget": {
        "codes": 292480,
        "scales": 0,
        "codebooks": 1536,
        "code_length_tables": 384,
        "raw_tensors": 16896,
        "container": 35832,
        "total": 347128
      },
      "huffman": {
        "layers": [
          {
            "name": "0.weight",
            "symbols": 4096,
            "entropy_bits": 3.9810159487874692,
            "lower_bound_bits": 16306.241326233474,
            "upper_bound_bits": 20402.241326233474,
            "achieved_bits": 16384.0,
            "achieved_bits_per_symbol": 4.0,
            "gap_to_entropy_percent": 0.47686448526569336,
            "alphabet": 16
          },
          {
            "name": "2.weight",
            "symbols": 65536,
            "entropy_bits": 3.9367467890905736,
            "lower_bound_bits": 257998.63756983983,
            "upper_bound_bits": 323534.63756983983,
            "achieved_bits": 259768.0,
            "achieved_bits_per_symbol": 3.9637451171875,
            "gap_to_entropy_percent": 0.6858030130803217,
            "alphabet": 16
          },
          {
            "name": "4.weight",
            "symbols": 4096,
            "entropy_bits": 3.9601127752551384,
            "lower_bound_bits": 16220.621927445047,
            "upper_bound_bits": 20316.62192744505,
            "achieved_bits": 16325.0,
            "achieved_bits_per_symbol": 3.985595703125,
            "gap_to_entropy_percent": 0.6434899538491079,
            "alphabet": 16
          }
        ],
        "code_length_histogram": {
          "3": 2,
          "4": 42,
          "5": 4
        },
        "total_symbols": 73728,
        "total_achieved_bits": 292477.0,
        "total_entropy_lower_bits": 290525.5008235184,
        "overhead_over_entropy_percent": 0.6717135573125033
      },
      "analytic": null,
      "analytic_relative_gap": null,
      "layers": [
        {
          "name": "0.weight",
          "kind": "codebook",
          "shape": [
            256,
            16
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.997378210908866,
          "rmse": 0.01008090932541839,
          "bits": 17024,
          "bits_per_weight": 4.15625,
          "sparsity": 0.0
        },
        {
          "name": "0.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "2.weight",
          "kind": "codebook",
          "shape": [
            256,
            256
          ],
          "numel": 65536,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9956047258986251,
          "rmse": 0.0039013988502875174,
          "bits": 260408,
          "bits_per_weight": 3.9735107421875,
          "sparsity": 0.0
        },
        {
          "name": "2.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "4.weight",
          "kind": "codebook",
          "shape": [
            16,
            256
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9956195734102243,
          "rmse": 0.003467104470517727,
          "bits": 16968,
          "bits_per_weight": 4.142578125,
          "sparsity": 0.0
        },
        {
          "name": "4.bias",
          "kind": "raw",
          "shape": [
            16
          ],
          "numel": 16,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_trained"
    },
    {
      "mode": "codebook",
      "config": {
        "mode": "codebook",
        "codebook_size": 32
      },
      "label": "codebook k=32",
      "archive_bytes": 52927,
      "fp32_bytes": 297024,
      "ratio": 5.611956090464225,
      "bits_per_weight": 5.70211161387632,
      "sparsity": 0.0,
      "encoded_params": 73728,
      "total_params": 74256,
      "cosine": 0.9987546028545555,
      "rmse": 0.0025915839797622303,
      "cosine_including_raw": 0.998767953578085,
      "rmse_including_raw": 0.0025823537669238117,
      "encoded_numel": 73728,
      "max_abs_error": 0.0758868083357811,
      "encode_seconds": 0.044884859000148936,
      "decode_seconds": 0.024589370000057897,
      "weights_per_second": 3019841.500608806,
      "bit_budget": {
        "codes": 367064,
        "scales": 0,
        "codebooks": 3072,
        "code_length_tables": 768,
        "raw_tensors": 16896,
        "container": 35616,
        "total": 423416
      },
      "huffman": {
        "layers": [
          {
            "name": "0.weight",
            "symbols": 4096,
            "entropy_bits": 4.9750976799751205,
            "lower_bound_bits": 20378.000097178094,
            "upper_bound_bits": 24474.000097178094,
            "achieved_bits": 20420.0,
            "achieved_bits_per_symbol": 4.9853515625,
            "gap_to_entropy_percent": 0.20610414477191252,
            "alphabet": 32
          },
          {
            "name": "2.weight",
            "symbols": 65536,
            "entropy_bits": 4.959144090640924,
            "lower_bound_bits": 325002.4671242436,
            "upper_bound_bits": 390538.4671242436,
            "achieved_bits": 326245.0,
            "achieved_bits_per_symbol": 4.9781036376953125,
            "gap_to_entropy_percent": 0.38231490571465354,
            "alphabet": 32
          },
          {
            "name": "4.weight",
            "symbols": 4096,
            "entropy_bits": 4.9613320995932915,
            "lower_bound_bits": 20321.616279934122,
            "upper_bound_bits": 24417.616279934122,
            "achieved_bits": 20389.0,
            "achieved_bits_per_symbol": 4.977783203125,
            "gap_to_entropy_percent": 0.3315864207731112,
            "alphabet": 32
          }
        ],
        "code_length_histogram": {
          "4": 3,
          "5": 87,
          "6": 6
        },
        "total_symbols": 73728,
        "total_achieved_bits": 367054.0,
        "total_entropy_lower_bits": 365702.08350135584,
        "overhead_over_entropy_percent": 0.3696770020286566
      },
      "analytic": null,
      "analytic_relative_gap": null,
      "layers": [
        {
          "name": "0.weight",
          "kind": "codebook",
          "shape": [
            256,
            16
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.999257870894033,
          "rmse": 0.005367685174617151,
          "bits": 21704,
          "bits_per_weight": 5.298828125,
          "sparsity": 0.0
        },
        {
          "name": "0.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "2.weight",
          "kind": "codebook",
          "shape": [
            256,
            256
          ],
          "numel": 65536,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9984121153460611,
          "rmse": 0.0023471961037765166,
          "bits": 327528,
          "bits_per_weight": 4.9976806640625,
          "sparsity": 0.0
        },
        {
          "name": "2.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "4.weight",
          "kind": "codebook",
          "shape": [
            16,
            256
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9985725148131502,
          "rmse": 0.001982982225775361,
          "bits": 21672,
          "bits_per_weight": 5.291015625,
          "sparsity": 0.0
        },
        {
          "name": "4.bias",
          "kind": "raw",
          "shape": [
            16
          ],
          "numel": 16,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_trained"
    },
    {
      "mode": "codebook",
      "config": {
        "mode": "codebook",
        "codebook_size": 64
      },
      "label": "codebook k=64",
      "archive_bytes": 62591,
      "fp32_bytes": 297024,
      "ratio": 4.745474588998419,
      "bits_per_weight": 6.7432665373841845,
      "sparsity": 0.0,
      "encoded_params": 73728,
      "total_params": 74256,
      "cosine": 0.9995520296052608,
      "rmse": 0.0015555117511217244,
      "cosine_including_raw": 0.9995705338342227,
      "rmse_including_raw": 0.0015499716553062128,
      "encoded_numel": 73728,
      "max_abs_error": 0.06119367480278015,
      "encode_seconds": 0.07543188399995415,
      "decode_seconds": 0.026308139000093433,
      "weights_per_second": 2822548.5656638914,
      "bit_budget": {
        "codes": 440960,
        "scales": 0,
        "codebooks": 6144,
        "code_length_tables": 1536,
        "raw_tensors": 16896,
        "container": 35192,
        "total": 500728
      },
      "huffman": {
        "layers": [
          {
            "name": "0.weight",
            "symbols": 4096,
            "entropy_bits": 5.9709828888737935,
            "lower_bound_bits": 24457.145912827058,
            "upper_bound_bits": 28553.145912827058,
            "achieved_bits": 24518.0,
            "achieved_bits_per_symbol": 5.98583984375,
            "gap_to_entropy_percent": 0.2488192505774922,
            "alphabet": 64
          },
          {
            "name": "2.weight",
            "symbols": 65536,
            "entropy_bits": 5.970959858155762,
            "lower_bound_bits": 391312.825264096,
            "upper_bound_bits": 456848.825264096,
            "achieved_bits": 391911.0,
            "achieved_bits_per_symbol": 5.9800872802734375,
            "gap_to_entropy_percent": 0.15286356523076527,
            "alphabet": 64
          },
          {
            "name": "4.weight",
            "symbols": 4096,
            "entropy_bits": 5.971394271092306,
            "lower_bound_bits": 24458.830934394085,
            "upper_bound_bits": 28554.830934394085,
            "achieved_bits": 24528.0,
            "achieved_bits_per_symbol": 5.98828125,
            "gap_to_entropy_percent": 0.28279792190986086,
            "alphabet": 64
          }
        ],
        "code_length_histogram": {
          "5": 4,
          "6": 181,
          "7": 5,
          "8": 2
        },
        "total_symbols": 73728,
        "total_achieved_bits": 440957.0,
        "total_entropy_lower_bits": 440228.80211131717,
        "overhead_over_entropy_percent": 0.16541350433920687
      },
      "analytic": null,
      "analytic_relative_gap": null,
      "layers": [
        {
          "name": "0.weight",
          "kind": "codebook",
          "shape": [
            256,
            16
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9997805060878023,
          "rmse": 0.0029202690522771688,
          "bits": 27080,
          "bits_per_weight": 6.611328125,
          "sparsity": 0.0
        },
        {
          "name": "0.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "2.weight",
          "kind": "codebook",
          "shape": [
            256,
            256
          ],
          "numel": 65536,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9993979183586198,
          "rmse": 0.001446880434914113,
          "bits": 394472,
          "bits_per_weight": 6.0191650390625,
          "sparsity": 0.0
        },
        {
          "name": "2.bias",
          "kind": "raw",
          "shape": [
            256
          ],
          "numel": 256,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0000000000000002,
          "rmse": 0.0
        },
        {
          "name": "4.weight",
          "kind": "codebook",
          "shape": [
            16,
            256
          ],
          "numel": 4096,
          "dtype": "float32",
          "exact": false,
          "cosine": 0.9994438011120356,
          "rmse": 0.0012368198402015137,
          "bits": 27088,
          "bits_per_weight": 6.61328125,
          "sparsity": 0.0
        },
        {
          "name": "4.bias",
          "kind": "raw",
          "shape": [
            16
          ],
          "numel": 16,
          "dtype": "float32",
          "exact": true,
          "cosine": 1.0,
          "rmse": 0.0
        }
      ],
      "checks": {
        "deterministic": true,
        "structure_preserved": true,
        "save_load_bit_exact": true,
        "raw_tensors_exact": true,
        "analytic_error_matches": true
      },
      "model": "mlp_trained"
    }
  ]
};
