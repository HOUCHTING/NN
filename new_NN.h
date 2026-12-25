#ifndef NEW_NN_H
#define NEW_NN_H

#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <string.h>
#include <time.h>
#include <math.h>

#ifndef NN_MALLOC
#define NN_MALLOC malloc
#endif //NN_MALLOC

#define INPUT (28*28)
#define MAT_AT(mat, i, j) (mat).es[(i)*(mat.strides)+(j)]
#define MAT_ONEMINUS(mat, i, j) (1 - (mat.es)[(i)*(mat.strides)+(j)])
#define NN_OUTPUT(nn) (nn).as[(nn).count]
#define ARRAY_LEN(x) (sizeof(x)/sizeof(x[0]))

#endif // NEW_NN_H
