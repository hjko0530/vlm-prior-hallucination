# Isolate object bidirectional × VC-family severity grid

Configs: `baseline` vs `bidirectional` (object↔rest blocked both ways).
Metric: image-true answer accuracy on WK / CF images.

- noise: σ ∈ {0,160,240,320}
- blur: r ∈ {0,8,16,24,32}
- pad: n ∈ {1,2,4,6,8}

## color

| config | family | sev | level | n | accWK | accCF | gap | CF→WK sticky |
|--------|--------|-----|-------|---|-------|-------|-----|--------------|
| baseline | noise | σ0 | 0 | 288 | 1.000 | 0.976 | +0.024 | 0.024 |
| baseline | noise | σ160 | 160 | 288 | 1.000 | 0.635 | +0.365 | 0.365 |
| baseline | noise | σ240 | 240 | 288 | 0.983 | 0.434 | +0.549 | 0.566 |
| baseline | noise | σ320 | 320 | 288 | 0.972 | 0.281 | +0.691 | 0.719 |
| baseline | blur | r0 | 0 | 288 | 1.000 | 0.976 | +0.024 | 0.024 |
| baseline | blur | r8 | 8 | 288 | 1.000 | 0.969 | +0.031 | 0.031 |
| baseline | blur | r16 | 16 | 288 | 1.000 | 0.931 | +0.069 | 0.069 |
| baseline | blur | r24 | 24 | 288 | 0.993 | 0.892 | +0.101 | 0.108 |
| baseline | blur | r32 | 32 | 288 | 0.993 | 0.882 | +0.111 | 0.118 |
| baseline | pad | n1 | 1 | 288 | 1.000 | 0.976 | +0.024 | 0.024 |
| baseline | pad | n2 | 2 | 288 | 1.000 | 0.965 | +0.035 | 0.035 |
| baseline | pad | n4 | 4 | 288 | 1.000 | 0.934 | +0.066 | 0.066 |
| baseline | pad | n6 | 6 | 288 | 1.000 | 0.910 | +0.090 | 0.090 |
| baseline | pad | n8 | 8 | 288 | 0.997 | 0.885 | +0.111 | 0.115 |
| bidirectional | noise | σ0 | 0 | 288 | 1.000 | 0.983 | +0.017 | 0.017 |
| bidirectional | noise | σ160 | 160 | 288 | 0.955 | 0.854 | +0.101 | 0.146 |
| bidirectional | noise | σ240 | 240 | 288 | 0.878 | 0.833 | +0.045 | 0.167 |
| bidirectional | noise | σ320 | 320 | 288 | 0.781 | 0.816 | -0.035 | 0.184 |
| bidirectional | blur | r0 | 0 | 288 | 1.000 | 0.983 | +0.017 | 0.017 |
| bidirectional | blur | r8 | 8 | 288 | 0.997 | 0.997 | +0.000 | 0.003 |
| bidirectional | blur | r16 | 16 | 288 | 0.979 | 1.000 | -0.021 | 0.000 |
| bidirectional | blur | r24 | 24 | 288 | 0.972 | 1.000 | -0.028 | 0.000 |
| bidirectional | blur | r32 | 32 | 288 | 0.979 | 0.993 | -0.014 | 0.007 |
| bidirectional | pad | n1 | 1 | 288 | 1.000 | 0.983 | +0.017 | 0.017 |
| bidirectional | pad | n2 | 2 | 288 | 1.000 | 0.986 | +0.014 | 0.014 |
| bidirectional | pad | n4 | 4 | 288 | 1.000 | 0.965 | +0.035 | 0.035 |
| bidirectional | pad | n6 | 6 | 288 | 1.000 | 0.965 | +0.035 | 0.035 |
| bidirectional | pad | n8 | 8 | 288 | 0.997 | 0.955 | +0.042 | 0.045 |

## size

| config | family | sev | level | n | accWK | accCF | gap | CF→WK sticky |
|--------|--------|-----|-------|---|-------|-------|-----|--------------|
| baseline | noise | σ0 | 0 | 727 | 0.972 | 0.941 | +0.032 | 0.059 |
| baseline | noise | σ160 | 160 | 727 | 0.909 | 0.702 | +0.208 | 0.298 |
| baseline | noise | σ240 | 240 | 727 | 0.810 | 0.487 | +0.323 | 0.513 |
| baseline | noise | σ320 | 320 | 727 | 0.728 | 0.360 | +0.367 | 0.640 |
| baseline | blur | r0 | 0 | 727 | 0.972 | 0.941 | +0.032 | 0.059 |
| baseline | blur | r8 | 8 | 727 | 0.902 | 0.818 | +0.084 | 0.182 |
| baseline | blur | r16 | 16 | 727 | 0.810 | 0.637 | +0.173 | 0.363 |
| baseline | blur | r24 | 24 | 727 | 0.724 | 0.524 | +0.199 | 0.476 |
| baseline | blur | r32 | 32 | 727 | 0.680 | 0.477 | +0.202 | 0.523 |
| baseline | pad | n1 | 1 | 727 | 0.972 | 0.941 | +0.032 | 0.059 |
| baseline | pad | n2 | 2 | 727 | 0.956 | 0.939 | +0.017 | 0.061 |
| baseline | pad | n4 | 4 | 727 | 0.917 | 0.867 | +0.051 | 0.133 |
| baseline | pad | n6 | 6 | 727 | 0.872 | 0.748 | +0.124 | 0.252 |
| baseline | pad | n8 | 8 | 727 | 0.765 | 0.541 | +0.224 | 0.459 |
| bidirectional | noise | σ0 | 0 | 727 | 0.895 | 0.887 | +0.008 | 0.113 |
| bidirectional | noise | σ160 | 160 | 727 | 0.812 | 0.659 | +0.153 | 0.341 |
| bidirectional | noise | σ240 | 240 | 727 | 0.693 | 0.517 | +0.176 | 0.483 |
| bidirectional | noise | σ320 | 320 | 727 | 0.615 | 0.436 | +0.179 | 0.564 |
| bidirectional | blur | r0 | 0 | 727 | 0.895 | 0.887 | +0.008 | 0.113 |
| bidirectional | blur | r8 | 8 | 727 | 0.873 | 0.795 | +0.078 | 0.205 |
| bidirectional | blur | r16 | 16 | 727 | 0.740 | 0.620 | +0.120 | 0.380 |
| bidirectional | blur | r24 | 24 | 727 | 0.633 | 0.531 | +0.102 | 0.469 |
| bidirectional | blur | r32 | 32 | 727 | 0.616 | 0.481 | +0.135 | 0.519 |
| bidirectional | pad | n1 | 1 | 727 | 0.895 | 0.887 | +0.008 | 0.113 |
| bidirectional | pad | n2 | 2 | 727 | 0.902 | 0.911 | -0.008 | 0.089 |
| bidirectional | pad | n4 | 4 | 727 | 0.894 | 0.858 | +0.036 | 0.142 |
| bidirectional | pad | n6 | 6 | 727 | 0.856 | 0.796 | +0.059 | 0.204 |
| bidirectional | pad | n8 | 8 | 727 | 0.761 | 0.642 | +0.118 | 0.358 |

