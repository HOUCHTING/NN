#include <stdio.h>
#include <stdlib.h>

int main(void)
{
    const size_t rows = 10;
    const size_t cols = 20;

    /* rows pointers, each pointing to cols ints. (The old code allocated
     * cols pointers of rows ints -- the dimensions were swapped.) */
    int **p = malloc(rows * sizeof(int *));
    if(p == NULL)
    {
        fprintf(stderr, "error: out of memory\n");
        return EXIT_FAILURE;
    }
    for(size_t i = 0; i < rows; ++i)
    {
        p[i] = malloc(cols * sizeof(int));
        if(p[i] == NULL)
        {
            fprintf(stderr, "error: out of memory\n");
            for(size_t k = 0; k < i; ++k) free(p[k]);
            free(p);
            return EXIT_FAILURE;
        }
        for(size_t j = 0; j < cols; ++j)
            p[i][j] = (int)(i * cols + j);
    }

    printf("p    = %p\n", (void *)p);
    printf("p[0] = %p\n", (void *)p[0]);
    printf("p[1] = %p\n", (void *)p[1]);
    printf("p[0][0] = %d, p[0][%zu] = %d\n", p[0][0], cols - 1, p[0][cols - 1]);
    printf("p[1][0] = %d, p[%zu][%zu] = %d\n",
           p[1][0], rows - 1, cols - 1, p[rows - 1][cols - 1]);
    /* Note: p[1] - p[0] would be undefined behaviour -- the rows are
     * separate allocations, so their addresses have no meaningful
     * difference. The old code printed that difference with %d. */

    for(size_t i = 0; i < rows; ++i) free(p[i]);
    free(p);
    return 0;
}
