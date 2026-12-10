# keel::sparse

Zero-STL C++20 Compressed Sparse Column (CSC) matrix and direct solver library built exclusively on [`keel`](https://github.com/keelcpp/keel), `-fno-exceptions -fno-rtti` compatible.

## SAST Tools

[![PVS-Studio](https://img.shields.io/badge/PVS--Studio-SAST%20Verified-01a8e5?style=for-the-badge)](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source)

[PVS-Studio](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source) - static code analyzer for Enterprise (C, C++, C#, Go, and Java) and Web (JS and TS) development.

## Features

- **CSC Storage (`SparseMatrix<T>`)**: 64-bit column pointers and row indices (`f32`, `f64`, `c32`, `c64`) with canonical sorted row indices and zero-dropping support.
- **Construction & Structural Ops**: `from_triplets`, `from_csc`, `from_dense`, `to_dense`, `eye`, `ones_pattern`, `from_diags`, `find_triplets`, transpose/conjugate transpose, and submatrix slicing.
- **Algebra & Linear Solvers**: Elementwise arithmetic (`add`, `ewise_mul`, `ewise_mul_dense`), SpMV/SpMM/SpGEMM, and direct Cholesky (`chol`), LU (`lu`), QR (`qr`), and linear-system `solve`.

## Quick Example

```cpp
#include <keel/sparse.h>

using namespace keel::sparse;

const keel::i64 rows[] = {0, 1};
const keel::i64 cols[] = {0, 1};
const keel::f64 vals[] = {2.0, 4.0};
auto A = from_triplets<keel::f64>(2, 2, rows, cols, vals);
if (A.is_ok()) {
    const keel::f64 rhs[] = {4.0, 12.0};
    auto x = solve(*A, rhs, 1, 2);
    (void)x;
}
```

## Build & Test

Target: `keel_sparse` (alias `keel::sparse`), tests: `test_sparse` and `test_guidelines_headers`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DKEEL_SPARSE_BUILD_TESTS=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

## License

Zero-Clause BSD ([0BSD](LICENSE)).
