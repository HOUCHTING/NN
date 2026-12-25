#define _POSIX_C_SOURCE 200809L /* getline() */
#define NN_IMPLEMENTATION
#include "NN.h"

#include <ctype.h>
#include <errno.h>
#include <stdint.h>

static const char *DEFAULT_TD = "../train.csv";

static void die(const char *msg)
{
    fprintf(stderr, "error: %s\n", msg);
    exit(EXIT_FAILURE);
}

/* Load a numeric CSV whose first column is the label and whose remaining
 * columns are raw 0-255 pixels. A non-numeric first line is treated as a
 * header and skipped. Rows/cols are inferred from the file (nothing is
 * hardcoded to 42000 rows), every row must have the same number of
 * fields, and a missing trailing newline is fine. */
Mat_float loadTD(const char *csvfile)
{
    printf("train file: %s\n", csvfile);

    FILE *fileptr = fopen(csvfile, "rb");
    if(fileptr == NULL)
    {
        fprintf(stderr, "error: cannot open train file '%s': %s\n",
                csvfile, strerror(errno));
        exit(EXIT_FAILURE);
    }

    float *data = NULL;
    size_t count = 0;     /* values stored so far */
    size_t capacity = 0;  /* values the allocation can hold */
    size_t rows = 0;
    size_t cols = 0;      /* fields per row, set by header/first row */

    char *line = NULL;
    size_t line_cap = 0;
    ssize_t line_len;
    size_t line_no = 0;
    int first_line = 1;

    while((line_len = getline(&line, &line_cap, fileptr)) != -1)
    {
        line_no++;
        char *p = line;
        while(isspace((unsigned char)*p)) p++;
        if(*p == '\0') continue; /* skip blank lines */

        if(first_line)
        {
            first_line = 0;
            char *end = NULL;
            (void)strtof(p, &end);
            if(end == p)
            {
                /* Header row (e.g. "label,pixel0,..."): remember its
                 * field count, then skip it instead of training on it
                 * as an all-zero sample. */
                cols = 1;
                for(char *q = p; *q != '\0'; ++q)
                    if(*q == ',') cols++;
                continue;
            }
        }

        size_t row_cols = 0;
        for(;;)
        {
            while(isspace((unsigned char)*p)) p++;
            char *end = NULL;
            float value = strtof(p, &end);
            if(end == p)
            {
                fprintf(stderr,
                        "error: %s:%zu: expected a number near '%s'\n",
                        csvfile, line_no, p);
                exit(EXIT_FAILURE);
            }
            if(count == capacity)
            {
                size_t new_capacity = capacity ? capacity * 2 : 8192;
                if(new_capacity > SIZE_MAX / sizeof(float))
                    die("train file is too large");
                float *grown = realloc(data, new_capacity * sizeof(float));
                if(grown == NULL) die("out of memory while loading train file");
                data = grown;
                capacity = new_capacity;
            }
            data[count++] = value;
            row_cols++;

            p = end;
            while(isspace((unsigned char)*p)) p++;
            if(*p == ',') { p++; continue; }
            if(*p == '\0') break;
            fprintf(stderr, "error: %s:%zu: unexpected character '%c'\n",
                    csvfile, line_no, *p);
            exit(EXIT_FAILURE);
        }

        if(cols == 0)
        {
            cols = row_cols;
        }
        else if(row_cols != cols)
        {
            fprintf(stderr,
                    "error: %s:%zu: expected %zu fields, got %zu\n",
                    csvfile, line_no, cols, row_cols);
            exit(EXIT_FAILURE);
        }
        rows++;
    }

    free(line);
    fclose(fileptr);

    if(rows == 0 || cols < 2)
    {
        free(data);
        die("train file has no data rows (need label + at least 1 pixel)");
    }

    Mat_float mat;
    mat.rows = rows;
    mat.cols = cols;
    mat.strides = cols;
    mat.es = data;
    printf("loaded %zu rows x %zu cols\n", mat.rows, mat.cols);
    return mat;
}

int main(int argc, char **argv)
{
    const char *td = DEFAULT_TD;
    size_t steps = 100000; /* single-sample SGD steps, not epochs */

    if(argc > 3)
    {
        fprintf(stderr, "usage: %s [train.csv] [steps]\n", argv[0]);
        return EXIT_FAILURE;
    }
    if(argc >= 2) td = argv[1];
    if(argc >= 3)
    {
        char *end = NULL;
        errno = 0;
        unsigned long long parsed = strtoull(argv[2], &end, 10);
        if(errno != 0 || end == argv[2] || *end != '\0' || parsed == 0)
        {
            fprintf(stderr, "error: invalid steps value '%s'\n", argv[2]);
            return EXIT_FAILURE;
        }
        steps = (size_t)parsed;
    }

    /* NN_SEED makes runs reproducible (used by tests); default is time. */
    const char *seed_env = getenv("NN_SEED");
    if(seed_env != NULL)
        srand((unsigned int)strtoul(seed_env, NULL, 10));
    else
        srand((unsigned int)time(NULL));

    Mat_float test = loadTD(td);
    if(test.cols != (size_t)(INPUT + 1))
    {
        fprintf(stderr,
                "error: expected %d columns (label + %d pixels), got %zu\n",
                INPUT + 1, INPUT, test.cols);
        matfloat_free(&test);
        return EXIT_FAILURE;
    }

    size_t array[] = {28*28, 20, 20, 10};
    NN my_network = nn_alloc(array, ARRAY_LEN(array));
    NN_train g = train_alloc(array, ARRAY_LEN(array));
    nn_initial(my_network);

    /* Inputs are normalized to [0,1] in forwardrelusoftmax() and weights
     * use He initialization, so gradients are O(1) and a plain SGD
     * learning rate around 0.01-0.1 is appropriate. The old 5e-9 only
     * made sense (barely) against unnormalized 0-255 inputs. */
    const float learning_rate = 0.05f;
    trainsoftmax(my_network, g, test, steps, learning_rate);

    Mat_float golden_mat = mat_alloc(float, 10, 1);
    Mat_float ans_col = ans_set(test, 8 % test.rows);
    onthot(golden_mat, ans_col);

    forwardrelusoftmax(my_network, ans_col);
    printmat(golden_mat, "golden", 4);
    printmat(NN_OUTPUT(my_network), "result", 4);
    printf("cost: %f\n", total_cost(my_network, golden_mat));

    matfloat_free(&golden_mat);
    train_free(&g);
    nn_free(&my_network);
    matfloat_free(&test);
    return 0;
}
