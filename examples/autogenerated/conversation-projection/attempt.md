# Cached-target representation training

Input types: finite Float32 feature and target matrices with equal row counts.
Output: encoder coefficients plus a receipt. Signed E5M3 codes contain nine
logical bits, independently of the buffer layout. Storage precision, product
rounding, reduction precision and Float32 optimizer updates are separate choices.

The primary Idriç Float32-vector probe is preserved in `ConversationVector.idric`.
Compiler ff4d852862a3942592f8ade9afde8d409d9803be rejected `Float32` after the
Prelude/base paths and record capitalization were corrected. The same numerical
boundary is needed here. This exact build failure justifies checked Ithon and
foreign NumPy buffers; it does not establish that every Idriç branch lacks the
type. The first language acceptance is this vector probe running with Float32
preserved, followed by contiguous matrices and numerical-library bindings.

The checked Ithon implementation keeps the Float32/NumPy baseline runnable.
Its E5M3 operands use low-nine-bit UInt16, FP16-position UInt16, or dense nine-bit
storage. Prealigned values are code << 7, so expansion can view binary16 bits.
Direct Float32-to-E5M3 rounding avoids Float16 double rounding. Explicit half
products and bounded chunk reductions avoid assuming a vendor's accumulator.
This explicit half implementation is currently much slower than Float32 BLAS.

Every optimizer update rebuilds its weight cache. Static feature conversion is
inside the training timer. Tests exhaust all 512 layouts, finite round trips,
nearest-even boundaries, signed zero, NaN, padding and length rejection, and
require identical trained coefficients from all three E5M3 layouts.

The GitHub workflow runs a public, standard-runner, synthetic numerical control
and retains trained weights. Its custom-shell entrypoint executes checked Ithon;
the temporary workflow file contains JSON configuration, not Bash. A useful
conversation-quality claim requires takeout-svm's corpus and evaluation evidence.

This workload has no rotations. Do not invent a rotation microbenchmark as
evidence about training. Packing, shifts, expansion, converted caches, matrix
products, reduction and optimizer updates all remain inside the timed workload.

Historical comparison before matching decoders and timing the final conversion.
Local 96×64 → 16, 80-step control, three runs: median Float32/Float32 0.930 ms;
E5M3 low16 with Float16 products/Float32 reduction 198.25 ms; FP16-position16
188.14 ms; dense9 211.38 ms. Those two decoders differed as well as their layouts. That comparison cannot attribute the difference to alignment even
 with identical coefficients. These are disposable x86 container
measurements, not actual private-corpus training or ARM performance. They do not
justify replacing the faster Float32 baseline. CI emits its own timing receipt.

## Matched controls

All three layouts pass through binary16 positions and the same conversion to
Float32. Low16 must shift once and dense9 must unpack first. The left-aligned
path checks its padding on consumption. The timer ends after the final deployed
weight conversion. Both fit errors are measured outside the timer. The training
error repeats the declared feature, product and accumulator precision. The
deployed error uses the original Float32 inputs and exported weights, preserving
the previous fit_mse field. A half accumulator rounds after each feature in order.
The Float32 baseline retains its matrix library.

With seed 17, unit input, unit target, two optimizer steps and unit rate, using
the previous cache even after rebuilding yields weight 2. The new check requires
weight 1 and zero loss. For input 1.03125, the same training example has zero
training error and deployed squared error 1/1024. The reduction check distinguishes
half and wide accumulators on 2048 + 1 − 2048. A step producing 65000 must fail
final conversion. These checked Ithon tests and the five-configuration synthetic
smoke run passed locally. The delayed-cache mutation failed the unit-weight check.
The real workload still needs measurements before choosing a representation.
