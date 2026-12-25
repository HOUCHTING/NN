#ifndef NN_H
#define NN_H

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

typedef struct {
    size_t rows;
    size_t cols;
    size_t strides;
    int* es;
} Mat_int;

typedef struct {
    size_t rows;
    size_t cols;
    size_t strides;
    float* es;
} Mat_float;

typedef struct {
    size_t count;
    size_t* arch;
    Mat_float *ws;
    Mat_float *bs;
    Mat_float *as;
} NN;

typedef struct {
    size_t count;
    size_t* arch;
    Mat_float *dws;
    Mat_float *dbs;
    Mat_float *das;
    Mat_float *dzs;
} NN_train;

Mat_int matint_alloc(size_t rows, size_t cols);
Mat_float matfloat_alloc(size_t rows, size_t cols);
void mat_copy(Mat_float dst, Mat_float src);
float randomfloat(float min, float max);
float relu(float a);
float sigmoid(float a);
void mat_sigmoid(Mat_float mat);
float def_sigmoid(float a);
void mat_initial(Mat_float mat, float min, float max);
void mat_zero(Mat_float mat);
void nn_initial(NN nn);
NN nn_alloc(size_t *arch , size_t arch_count);
NN_train train_alloc(size_t *arch , size_t arch_count);
void printmat_int(Mat_int mat, const char* name, int padding);
void printmat_float(Mat_float mat, const char* name, int padding);
void mat_dot(Mat_float Dst, Mat_float A, Mat_float B);
void mat_multiply(Mat_float Dst, Mat_float A, Mat_float B);
void mat_dot_tranA(Mat_float Dst, Mat_float A, Mat_float B);
void mat_dot_tranB(Mat_float Dst, Mat_float A, Mat_float B);
void mat_add(Mat_float Dst, Mat_float A, Mat_float B);
void mat_minus(Mat_float Dst, Mat_float A, Mat_float B);
void mat_divide(Mat_float Dst, int number);
void forward(NN nn, Mat_float data);
void cost_mse(Mat_float g, Mat_float golden, Mat_float output);
float total_cost(NN nn, Mat_float golden);
void backward(NN ti, NN_train g, Mat_float gloden);
void updateNN(NN ti, NN_train g, float eps);
Mat_float ans_set(Mat_float testset, size_t d);
void onthot(Mat_float Dst, Mat_float ans_col);
void train(NN ti, NN_train g, Mat_float test, size_t epoch, float eps);
Mat_float mat_at_row(Mat_float m, size_t row);
Mat_float mat_at_col(Mat_float m, size_t col);

/* Additional public functions (previously only defined under
 * NN_IMPLEMENTATION, so other translation units could not call them). */
void matfloat_realloc(Mat_float *m);
void matfloat_free(Mat_float *m);
void nn_free(NN *nn);
void train_free(NN_train *g);
float deriverelu(float a);
void mat_relu(Mat_float mat);
void mat_deriverelu(Mat_float Dst, Mat_float mat);
void mat_softmax(Mat_float mat);
void mat_fill(Mat_float A, int n);
void clean_nn_output_result(NN nn);
void release_and_create(NN_train train);
void print_nn(NN nn, int padding);
void mat_multiplyoneminus(Mat_float Dst, Mat_float A);
void forwardrelusoftmax(NN nn, Mat_float data);
void backwardrelusoftmax(NN ti, NN_train g, Mat_float golden);
void trainsoftmax(NN ti, NN_train g, Mat_float test, size_t epoch, float eps);

#define mat_alloc(type, rows, cols) \
    ((mat##type##_alloc)  \
        (rows, cols)    \
    )

#define printmat(mat, name, padding) _Generic((mat), \
    Mat_int: printmat_int,             \
    Mat_float: printmat_float          \
)(mat, name, padding)

#define PRINT_MAT(mat) _Generic((mat), \
    Mat_int: printmat_int,             \
    Mat_float: printmat_float          \
)(mat, #mat, 4)


#endif // NN_H

#ifdef NN_IMPLEMENTATION

Mat_int matint_alloc(size_t rows, size_t cols)
{
    Mat_int m = {.rows = rows, .cols = cols, .strides = cols};
    m.es = malloc((sizeof(*m.es)*rows*cols));
    assert(rows == 0 || cols == 0 || m.es != NULL);
    return m;
}

Mat_float matfloat_alloc(size_t rows, size_t cols)
{
    Mat_float m = {.rows = rows, .cols = cols, .strides = cols};
    m.es = malloc((sizeof(*m.es)*rows*cols));
    assert(rows == 0 || cols == 0 || m.es != NULL);
    return m;
}

void matfloat_realloc(Mat_float *m)
{
    free(m->es);
    m->es = malloc(sizeof(*m->es) * m->rows * m->cols);
    assert(m->rows == 0 || m->cols == 0 || m->es != NULL);
    m->strides = m->cols;
}

void matfloat_free(Mat_float *m)
{
    if(m == NULL) return;
    free(m->es);
    m->es = NULL;
    m->rows = 0;
    m->cols = 0;
    m->strides = 0;
}

void nn_free(NN *nn)
{
    if(nn == NULL) return;
    for(size_t l = 0; l < nn->count; ++l)
    {
        matfloat_free(&nn->ws[l]);
        matfloat_free(&nn->bs[l]);
    }
    for(size_t l = 0; l <= nn->count; ++l)
    {
        matfloat_free(&nn->as[l]);
    }
    free(nn->ws);
    free(nn->bs);
    free(nn->as);
    nn->ws = NULL;
    nn->bs = NULL;
    nn->as = NULL;
    /* nn->arch is borrowed from the caller and is not freed here. */
    nn->arch = NULL;
    nn->count = 0;
}

void train_free(NN_train *g)
{
    if(g == NULL) return;
    for(size_t l = 0; l < g->count; ++l)
    {
        matfloat_free(&g->dws[l]);
        matfloat_free(&g->dbs[l]);
    }
    for(size_t l = 0; l <= g->count; ++l)
    {
        matfloat_free(&g->das[l]);
        matfloat_free(&g->dzs[l]);
    }
    free(g->dws);
    free(g->dbs);
    free(g->das);
    free(g->dzs);
    g->dws = NULL;
    g->dbs = NULL;
    g->das = NULL;
    g->dzs = NULL;
    /* g->arch is borrowed from the caller and is not freed here. */
    g->arch = NULL;
    g->count = 0;
}

void mat_copy(Mat_float dst, Mat_float src)
{
    assert(dst.cols == src.cols);
    assert(dst.rows == src.rows);
    for(size_t r = 0; r < dst.rows; ++r)
    {
        for(size_t c = 0; c < dst.cols; ++c)
        {
            MAT_AT(dst, r, c) = MAT_AT(src, r, c);
        }   
    }
}
float randomfloat(float min, float max)
{
    float number = ((float)rand() / (float)RAND_MAX) * ((float)max - (float)min) + (float)min;
    return number;
}

float relu(float a)
{
    return (a > 0)? a : 0;
}

void mat_relu(Mat_float mat)
{
    for(size_t r = 0 ; r < mat.rows; ++r)
    {
        for(size_t c = 0; c < mat.cols; ++c)
        {
            MAT_AT(mat, r, c) = relu(MAT_AT(mat, r, c));
        }
    }
}


float deriverelu(float a)
{
    return (a > 0)? 1 : 0;
}

void mat_deriverelu(Mat_float Dst, Mat_float mat)
{
    assert(Dst.rows == mat.rows);
    assert(Dst.cols == mat.cols);
    for(size_t r = 0; r < Dst.rows; ++r)
    {
        for(size_t c = 0; c < Dst.cols; ++c)
        {
            MAT_AT(Dst, r, c) = deriverelu(MAT_AT(mat, r, c));
        }
    }
}

float sigmoid(float a)
{
    return 1/(1 + exp(-a));
}

float def_sigmoid(float a)
{
    return sigmoid(a) * (1 - sigmoid(a));
}

void mat_sigmoid(Mat_float mat)
{
    for(size_t i = 0 ; i < mat.rows; ++i)
    {
        for(size_t j = 0; j < mat.cols; ++j)
        {
            MAT_AT(mat, i, j) = sigmoid(MAT_AT(mat, i, j));
        }
    }
}

void mat_softmax(Mat_float mat)
{
    if(mat.rows == 0 || mat.cols == 0) return;

    /* Subtract the maximum logit (not a fixed constant) so exp() can
     * neither overflow for large logits nor underflow to a zero total
     * for very negative logits. */
    float max = MAT_AT(mat, 0, 0);
    for(size_t i = 0 ; i < mat.rows; ++i)
    {
        for(size_t j = 0; j < mat.cols; ++j)
        {
            if(MAT_AT(mat, i, j) > max) max = MAT_AT(mat, i, j);
        }
    }

    double total = 0;
    for(size_t i = 0 ; i < mat.rows; ++i)
    {
        for(size_t j = 0; j < mat.cols; ++j)
        {
            total += exp((double)MAT_AT(mat, i, j) - (double)max);
        }
    }
    for(size_t i = 0 ; i < mat.rows; ++i)
    {
        for(size_t j = 0; j < mat.cols; ++j)
        {
            MAT_AT(mat, i, j) =
                (float)(exp((double)MAT_AT(mat, i, j) - (double)max) / total);
        }
    }
}

void mat_initial(Mat_float mat, float min, float max)
{
    for(size_t i = 0 ; i < mat.rows; ++i)
    {
        for(size_t j = 0; j < mat.cols; ++j)
        {
            MAT_AT(mat, i, j) = randomfloat(min, max);
        }
    }
}

void mat_zero(Mat_float mat)
{
    for(size_t i = 0 ; i < mat.rows; ++i)
    {
        for(size_t j = 0; j < mat.cols; ++j)
        {
            MAT_AT(mat, i, j) = 0.0f;
        }
    }
}

void nn_initial(NN nn)
{
    for(size_t l = 0; l < nn.count; ++l)
    {
        /* He initialization for ReLU layers: weights ~ U(-a, a) with
         * a = sqrt(6 / fan_in), so Var(w) = 2 / fan_in regardless of
         * layer width (the old fixed +/-0.2 made the 784-wide first
         * layer explode). Biases start at zero. */
        float limit = sqrtf(6.0f / (float)nn.ws[l].cols);
        mat_initial(nn.ws[l], -limit, limit);
        mat_zero(nn.bs[l]);
    }
}

void mat_fill(Mat_float A, int n)
{
    for(size_t r = 0; r < A.rows; ++r)
    {
        for(size_t c = 0; c < A.cols; ++c)
        {
            MAT_AT(A, r, c) = (float)n;
        }
    }
}

NN nn_alloc(size_t *arch , size_t arch_count)
{
    assert(arch != NULL);
    assert(arch_count >= 2);
    NN nn;
    nn.count = arch_count - 1;

    nn.arch = arch;
    nn.ws = malloc(sizeof(*nn.ws)*nn.count);
    assert(nn.ws != NULL);
    nn.bs = malloc(sizeof(*nn.bs)*nn.count);
    assert(nn.bs != NULL);
    nn.as = malloc(sizeof(*nn.as)*arch_count);
    assert(nn.as != NULL);

    nn.as[0] = mat_alloc(float, arch[0], 1);
    mat_fill(nn.as[0], 0);

    for(size_t l = 1; l < arch_count; ++l)
    {
        nn.ws[l-1] = mat_alloc(float, arch[l], nn.as[l-1].rows);
        mat_fill(nn.ws[l-1], 0);
        nn.bs[l-1] = mat_alloc(float, arch[l], 1);
        mat_fill(nn.bs[l-1], 0);
        nn.as[l] = mat_alloc(float, arch[l], 1);
        mat_fill(nn.as[l], 0);
    }
    return nn;
}

NN_train train_alloc(size_t *arch , size_t arch_count)
{
    assert(arch != NULL);
    assert(arch_count >= 2);
    NN_train train;
    train.count = arch_count - 1;

    train.arch = arch;
    train.dws = malloc(sizeof(*train.dws)*train.count);
    assert(train.dws != NULL);
    train.dbs = malloc(sizeof(*train.dbs)*train.count);
    assert(train.dbs != NULL);
    train.das = malloc(sizeof(*train.das)*arch_count);
    assert(train.das != NULL);
    train.dzs = malloc(sizeof(*train.dzs)*arch_count);
    assert(train.dzs != NULL);

    train.das[0] = mat_alloc(float, arch[0], 1);
    mat_fill(train.das[0], 0);
    train.dzs[0] = mat_alloc(float, arch[0], 1);
    mat_fill(train.dzs[0], 0);

    for(size_t l = 1; l < arch_count; ++l)
    {
        train.dws[l-1] = mat_alloc(float, arch[l], train.das[l-1].rows);
        mat_fill(train.dws[l-1], 0);
        train.dbs[l-1] = mat_alloc(float, arch[l], 1);
        mat_fill(train.dbs[l-1], 0);
        train.das[l] = mat_alloc(float, arch[l], 1);
        mat_fill(train.das[l], 0);
        train.dzs[l] = mat_alloc(float, arch[l], 1);
        mat_fill(train.dzs[l], 0);
    }
    return train;
}

void clean_nn_output_result(NN nn)
{
    /* Include as[nn.count], the output layer. */
    for(size_t l = 0; l <= nn.count; ++l)
    {
        for(size_t r = 0; r < nn.as[l].rows; ++r)
        {
           for(size_t c = 0; c < nn.as[l].cols; ++c)
            {
                MAT_AT(nn.as[l], r, c) = 0;
            } 
        } 
    }
}

void release_and_create(NN_train train)
{
    matfloat_realloc(&train.das[0]);
    matfloat_realloc(&train.dzs[0]);

    for(size_t l = 1; l < train.count + 1; ++l)
    {
        matfloat_realloc(&train.dws[l-1]);
        matfloat_realloc(&train.dbs[l-1]);
        matfloat_realloc(&train.das[l]);
        matfloat_realloc(&train.dzs[l]);
    }
}

void printmat_int(Mat_int mat, const char* name, int padding)
{
    //printf("rows: %zu cols: %zu\n", mat.rows, mat.cols);
    printf("%*s", (int)padding, "");
    printf("%*s %s = [\n", (int)padding, "", name);
    for(size_t i = 0; i < mat.rows; ++i)
    {
        printf("%*s", (int)padding*2, "");
        for(size_t j = 0; j < mat.cols; ++j)
        {
            printf("%d ", MAT_AT(mat, i, j));
        }
        printf("\n");
    }
    printf("%*s", (int)padding, "");
    printf("]\n");
}

void printmat_float(Mat_float mat, const char* name, int padding)
{
    //printf("rows: %zu cols: %zu\n", mat.rows, mat.cols);

    printf("%*s%s = [\n", (int)padding, "", name);
    for(size_t i = 0; i < mat.rows; ++i)
    {   
        printf("%*s", (int)padding*2, "");
        for(size_t j = 0; j < mat.cols; ++j)
        {
            printf("%.2f ", MAT_AT(mat, i, j));
        }
        printf("\n");
    }
    printf("%*s", (int)padding, "");
    printf("]\n");
}

void print_nn(NN nn, int padding)
{   
    size_t arch_count = nn.count + 1;

    printf("%s", "the NN structure is:\n    ");
    for(size_t s = 0; s < arch_count; ++s)
    {
        printf("%zu ", nn.as[s].rows);
    }
    printf("\n");
    
    printf("NN = [\n");
    //printf("%*s %s = [\n", (int)padding, "", name);
    //printf("%*s %s = [\n", (int)padding, "", name);
    char buf[256];
    for(size_t l = 0; l < nn.count; ++l)
    {
        snprintf(buf, sizeof(buf), "ws%zu", l);
        printmat(nn.ws[l], buf, padding);
        snprintf(buf, sizeof(buf), "bs%zu", l);
        printmat(nn.bs[l], buf, padding);
    }
    printf("]");
}

void mat_dot(Mat_float Dst, Mat_float A, Mat_float B)
{
    assert(A.cols == B.rows);
    assert(Dst.rows == A.rows);
    assert(Dst.cols == B.cols);
    for(size_t i = 0; i < A.rows; ++i)
    {
        for(size_t j = 0; j < B.cols; ++j)
        {
            float result = 0;
            for(size_t k = 0; k < A.cols; ++k)
            {
                
                result += MAT_AT(A, i, k) * MAT_AT(B, k, j);
            }
            MAT_AT(Dst, i, j) = result;
        }
    }
}

void mat_multiply(Mat_float Dst, Mat_float A, Mat_float B)
{
    assert(Dst.rows == A.rows);
    assert(Dst.cols == A.cols);
    assert(Dst.rows == B.rows);
    assert(Dst.cols == B.cols);
    for(size_t i = 0; i < A.rows; ++i)
    {
        for(size_t j = 0; j < A.cols; ++j)
        {
            MAT_AT(Dst, i, j) = MAT_AT(A, i, j) * MAT_AT(B, i, j);
        }
    }
}

void mat_multiplyoneminus(Mat_float Dst, Mat_float A)
{
    assert(Dst.rows == A.rows);
    assert(Dst.cols == A.cols);
    for(size_t i = 0; i < A.rows; ++i)
    {
        for(size_t j = 0; j < A.cols; ++j)
        {
            MAT_AT(Dst, i, j) = MAT_AT(Dst, i, j) * MAT_ONEMINUS(A, i, j);
        }
    }
}

void mat_dot_tranA(Mat_float Dst, Mat_float A, Mat_float B)
{
    assert(A.rows == B.rows);
    assert(Dst.rows == A.cols);
    assert(Dst.cols == B.cols);
    for(size_t i = 0; i < A.cols; ++i)
    {
        for(size_t j = 0; j < B.cols; ++j)
        {
            float result = 0;
            for(size_t k = 0; k < A.rows; ++k)
            {
                result += MAT_AT(A, k, i) * MAT_AT(B, k, j);
            }
            MAT_AT(Dst, i, j) = result;
        }
    }
}
void mat_dot_tranB(Mat_float Dst, Mat_float A, Mat_float B)
{
    assert(A.cols == B.cols);
    assert(Dst.rows == A.rows);
    assert(Dst.cols == B.rows);
    for(size_t i = 0; i < A.rows; ++i)
    {
        for(size_t j = 0; j < B.rows; ++j)
        {
            float result = 0;
            for(size_t k = 0; k < A.cols; ++k)
            {
                result += MAT_AT(A, i, k) * MAT_AT(B, j, k);
            }
            MAT_AT(Dst, i, j) = result;
        }
    }
}

void mat_add(Mat_float Dst, Mat_float A, Mat_float B)
{
    assert(A.cols == B.cols);
    assert(A.rows == B.rows);
    assert(Dst.cols == B.cols);
    assert(Dst.rows == B.rows);

    for(size_t r = 0; r < A.rows; ++r)
    {
        for(size_t c = 0; c < B.cols; ++c)
        {
            MAT_AT(Dst, r, c) = MAT_AT(A, r, c) + MAT_AT(B, r, c);
        }
    }
}

void mat_minus(Mat_float Dst, Mat_float A, Mat_float B)
{
    assert(A.cols == B.cols);
    assert(A.rows == B.rows);
    assert(Dst.cols == B.cols);
    assert(Dst.rows == B.rows);

    for(size_t r = 0; r < A.rows; ++r)
    {
        for(size_t c = 0; c < A.cols; ++c)
        {
            MAT_AT(Dst, r, c) = MAT_AT(A, r, c) - MAT_AT(B, r, c);
        }
    }
}

void mat_divide(Mat_float Dst, int number)
{
    assert(number != 0);
    for(size_t r = 0; r < Dst.rows; ++r)
    {
        for(size_t c = 0; c < Dst.cols; ++c)
        {
            MAT_AT(Dst, r, c) = MAT_AT(Dst, r, c) / (float)number;
        }
    }
}

void forward(NN nn, Mat_float data)
{
    assert(nn.count >= 1);
    assert(data.rows == 1);
    /* One label column followed by arch[0] raw pixels (784 for MNIST). */
    assert(data.cols == nn.arch[0] + 1);
    for(size_t i = 0; i < nn.arch[0]; ++i)
    {
        /* Normalize raw 0-255 pixels to roughly [0, 1]. */
        MAT_AT(nn.as[0], i, 0) = MAT_AT(data, 0, i+1) / 255.0f;
    }
    for(size_t l = 0; l < nn.count; ++l)
    {
        mat_dot(nn.as[l+1], nn.ws[l], nn.as[l]);
        mat_add(nn.as[l+1], nn.as[l+1], nn.bs[l]);
        mat_sigmoid(nn.as[l+1]);
    }
}

void forwardrelusoftmax(NN nn, Mat_float data)
{
    assert(nn.count >= 1);
    assert(data.rows == 1);
    /* One label column followed by arch[0] raw pixels (784 for MNIST). */
    assert(data.cols == nn.arch[0] + 1);
    for(size_t i = 0; i < nn.arch[0]; ++i)
    {
        /* Normalize raw 0-255 pixels to roughly [0, 1]. */
        MAT_AT(nn.as[0], i, 0) = MAT_AT(data, 0, i+1) / 255.0f;
    }
    for(size_t l = 0; l + 1 < nn.count; ++l)
    {
        mat_dot(nn.as[l+1], nn.ws[l], nn.as[l]);
        mat_add(nn.as[l+1], nn.as[l+1], nn.bs[l]);
        mat_relu(nn.as[l+1]);
    }
    mat_dot(nn.as[nn.count], nn.ws[nn.count-1], nn.as[nn.count-1]);
    mat_add(nn.as[nn.count], nn.as[nn.count], nn.bs[nn.count-1]);
    mat_softmax(nn.as[nn.count]);
}

void cost_mse(Mat_float cost, Mat_float golden, Mat_float output)
{
    assert(golden.rows == output.rows);
    assert(golden.cols == output.cols);
    assert(cost.rows == golden.rows);
    assert(cost.cols == 1);

    for(size_t t = 0; t < golden.rows; ++t)
    {
        MAT_AT(cost, t, 0) = (pow((MAT_AT(golden, t, 0) - MAT_AT(output, t, 0)), 2.0f))/ 2.0f;
    }
}

float total_cost(NN nn, Mat_float golden)
{
    assert(golden.cols == 1);
    assert(golden.rows == NN_OUTPUT(nn).rows);
    float cost = 0;
    for(size_t t = 0; t < golden.rows; ++t)
    {
        cost += (pow((MAT_AT(golden, t, 0) - MAT_AT(NN_OUTPUT(nn), t, 0)), 2.0f));
    }
    return cost / nn.arch[nn.count];
}

void backward(NN ti, NN_train g, Mat_float golden)
{
    assert(ti.count >= 1);
    size_t ac = ti.count - 1;

    // da
    mat_fill(g.das[ac + 1], 0);
    mat_minus(g.das[ac + 1], ti.as[ac + 1], golden);

    // dz
    mat_fill(g.dzs[ac + 1], 0);
    mat_multiply(g.dzs[ac + 1], g.das[ac + 1], ti.as[ac + 1]);
    mat_multiplyoneminus(g.dzs[ac + 1], ti.as[ac + 1]);
    
    for(size_t l = ac; l > 0; --l)
    {
        // dw
        mat_fill(g.dws[l], 0);
        mat_dot_tranB(g.dws[l], g.dzs[l + 1] ,ti.as[l]);

        // db
        mat_fill(g.dbs[l], 0);
        mat_copy(g.dbs[l], g.dzs[l + 1]);
        // da
        mat_fill(g.das[l], 0);
        mat_dot_tranA(g.das[l], ti.ws[l], g.dzs[l+1]);
        // dz
        mat_fill(g.dzs[l], 0);

        mat_multiply(g.dzs[l], g.das[l], ti.as[l]);
        mat_multiplyoneminus(g.dzs[l], ti.as[l]);
 
    } 
    // dw
    mat_fill(g.dws[0], 0);
    mat_dot_tranB(g.dws[0], g.dzs[0 + 1] ,ti.as[0]);
    // db
    mat_fill(g.dbs[0], 0);
    mat_copy(g.dbs[0], g.dzs[0 + 1]);  
}

/*
void backwardrelusoftmax(NN ti, NN_train g, Mat_float golden)
{
    size_t ac = ti.count - 1;
    // da
    mat_fill(g.das[ac + 1], 0);
    mat_minus(g.das[ac + 1], ti.as[ac + 1], golden);

    // dz
    // mat_fill(g.dzs[ac + 1], 0);
    // mat_multiply(g.dzs[ac + 1], g.das[ac + 1], ti.as[ac + 1]);
    // mat_multiplyoneminus(g.dzs[ac + 1], ti.as[ac + 1]);
    
    for(size_t l = ac; l > 0; --l)
    {
        // dw
        mat_fill(g.dws[l], 0);
        mat_dot_tranB(g.dws[l], g.das[l + 1] ,ti.as[l]);

        // db
        mat_fill(g.dbs[l], 0);
        mat_copy(g.dbs[l], g.das[l + 1]);

        // dz
        mat_fill(g.dzs[l], 0);
        mat_deriverelu(g.dzs[l], ti.as[l]);

        // da
        mat_fill(g.das[l], 0);
        mat_multiply(g.das[l], g.das[l], g.dzs[l]);
        //mat_dot_tranA(g.das[l], ti.ws[l], g.dzs[l+1]);
    
    } 
    // dw
    mat_fill(g.dws[0], 0);
    mat_dot_tranB(g.dws[0], g.dzs[0 + 1] ,ti.as[0]);
    // db
    mat_fill(g.dbs[0], 0);
    mat_copy(g.dbs[0], g.dzs[0 + 1]);  
}
*/
void backwardrelusoftmax(NN ti, NN_train g, Mat_float golden)
{
    assert(ti.count >= 1);
    size_t ac = ti.count - 1;

    // dz
    mat_fill(g.dzs[ac + 1], 0);
    mat_minus(g.dzs[ac + 1], ti.as[ac + 1], golden);

    // da
    mat_fill(g.das[ac + 1], 0);
    //mat_dot_tranB(g.das[ac + 1], g.dzs[ac + 1], ti.as[ac]);
   
    for(size_t l = ac; l > 0; --l)
    {
        // dw
        mat_fill(g.dws[l], 0);
        mat_dot_tranB(g.dws[l], g.dzs[l + 1], ti.as[l]);
        // db
        mat_fill(g.dbs[l], 0);
        mat_copy(g.dbs[l], g.dzs[l + 1]);
        // da
        mat_fill(g.das[l], 0);
        mat_dot_tranA(g.das[l], ti.ws[l], g.dzs[l+1]);
        // dz
        mat_fill(g.dzs[l], 0);
        /* ReLU derivative of layer l itself, not layer l+1
         * (as[l+1] also has the wrong size: 10 vs 20 here,
         * which read past the end of the allocation). */
        mat_deriverelu(g.dzs[l], ti.as[l]);
        mat_multiply(g.dzs[l], g.das[l], g.dzs[l]);
       
        
    } 
    // dw
    mat_fill(g.dws[0], 0);
    mat_dot_tranB(g.dws[0], g.dzs[0 + 1], ti.as[0]);
    // db
    mat_fill(g.dbs[0], 0);
    mat_copy(g.dbs[0], g.dzs[0 + 1]);  
}

void updateNN(NN ti, NN_train g, float eps)
{
    for(size_t l = 0; l < ti.count; ++l)
    {
        assert(ti.ws[l].rows == g.dws[l].rows);
        assert(ti.ws[l].cols == g.dws[l].cols);
        assert(ti.bs[l].rows == g.dbs[l].rows);
        assert(ti.bs[l].cols == g.dbs[l].cols);
        for(size_t i = 0; i < ti.ws[l].rows; ++i)
        {
            for(size_t j = 0; j < ti.ws[l].cols; ++j)
            {
                MAT_AT(ti.ws[l], i, j) = MAT_AT(ti.ws[l], i, j) - eps*MAT_AT(g.dws[l], i, j);
            }
        }
        for(size_t i = 0; i < ti.bs[l].rows; ++i)
        {
            for(size_t j = 0; j < ti.bs[l].cols; ++j)
            {
                MAT_AT(ti.bs[l], i, j) = MAT_AT(ti.bs[l], i, j) - eps*MAT_AT(g.dbs[l], i, j);
            }
        }
    }
}

Mat_float ans_set(Mat_float testset, size_t d)
{
    return mat_at_row(testset, d);
}

void onthot(Mat_float Dst, Mat_float ans_col)
{
    assert(Dst.cols == 1);
    assert(Dst.rows >= 1);
    assert(ans_col.rows == 1);
    assert(ans_col.cols >= 1);
    float label = MAT_AT(ans_col, 0, 0);
    if(!(label >= 0.0f && label < (float)Dst.rows))
    {
        fprintf(stderr, "onthot: label %f out of range [0, %zu)\n",
                (double)label, Dst.rows);
        abort();
    }
    mat_zero(Dst);
    MAT_AT(Dst, (size_t)label, 0) = 1;
}

void train(NN ti, NN_train g, Mat_float test, size_t epoch, float eps)
{
    assert(test.rows >= 1);
    /* Allocated once and reused; the old code leaked one per sample. */
    Mat_float golden_mat = mat_alloc(float, ti.arch[ti.count], 1);
    for(size_t t = 0; t < epoch; ++t)
    {
        size_t set = t % test.rows;
        Mat_float ans_col = ans_set(test, set);
        onthot(golden_mat, ans_col);

        forward(ti, ans_col);
        /* Cost of this sample, after forward (it used to be printed
         * before forward, i.e. the previous sample's output). */
        if(t % 1000 == 0)
            printf("step %zu cost: %f\n", t, total_cost(ti, golden_mat));
        backward(ti, g, golden_mat);
        updateNN(ti, g, eps);
        clean_nn_output_result(ti);
        /* Gradient buffers are fully overwritten by backward();
         * no need to free/realloc them every sample. */
    }
    matfloat_free(&golden_mat);
}

void trainsoftmax(NN ti, NN_train g, Mat_float test, size_t epoch, float eps)
{
    assert(test.rows >= 1);
    /* Allocated once and reused; the old code leaked one per sample. */
    Mat_float golden_mat = mat_alloc(float, ti.arch[ti.count], 1);
    for(size_t t = 0; t < epoch; ++t)
    {
        size_t set = t % test.rows;
        Mat_float ans_col = ans_set(test, set);
        onthot(golden_mat, ans_col);

        forwardrelusoftmax(ti, ans_col);
        /* Cost of this sample, after forward (it used to be printed
         * before forward, i.e. the previous sample's output). */
        if(t % 1000 == 0)
            printf("step %zu cost: %f\n", t, total_cost(ti, golden_mat));
        backwardrelusoftmax(ti, g, golden_mat);
        updateNN(ti, g, eps);
        clean_nn_output_result(ti);
        /* Gradient buffers are fully overwritten by backward();
         * no need to free/realloc them every sample. */
    }
    matfloat_free(&golden_mat);
}

Mat_float mat_at_row(Mat_float m, size_t row)
{
    assert(row < m.rows);
    return (Mat_float)
    {
        .rows = 1,
        .cols = m.cols,
        .strides = m.strides,
        .es = m.es + (row * m.strides)
    };
}
Mat_float mat_at_col(Mat_float m, size_t col)
{
    assert(col < m.cols);
    return (Mat_float)
    {
        .rows = m.rows,
        .cols = 1,
        .strides = m.strides,
        .es = m.es + col
    };
}
// [2, 1, 1]

// void creatematrix()
// {
    
// }

// void createmodel()
// (

// )

#endif // NN_IMPLEMENTATION