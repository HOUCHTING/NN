#include<stdio.h>
#include<stdlib.h>

size_t rows = 10;
size_t cols = 20;

int main()
{
    int **p = malloc(cols * sizeof(int *));
    for(size_t i = 0; i < rows; ++i)
    {
        (p)[i] = malloc(rows * sizeof(int));
    }

    printf("**p %p\n", p);
    printf("p[1] %p\n", p[0]);
    printf("p[2] %p\n", p[1]);
    printf("avg %d\n", (p[1] - p[0]) /sizeof(int*));
    printf("avg %d\n", (p[2] - p[1]) /sizeof(int*));

    return 0;
}