#define NN_IMPLEMENTATION
#include "NN.h"

#define DATA_NUMBER 42000
#define MAX_LINE_SIZE 100000




const char* TD = "../train.csv";

Mat_float loadTD(const char* csvfile)
{
    Mat_float mat = {0};
    printf("train file: %s\n", csvfile);

    FILE *fileptr;
    fileptr = fopen(csvfile, "rb");
    assert(fileptr != NULL);

    size_t dn = 0;
    int c;
    while((c = fgetc(fileptr)) != EOF)
    {
        if(c == ',' || c == '\n') dn++;
    };
    
    printf("data number: %zu\n", dn);

    int rows = DATA_NUMBER;
    int cols = dn/DATA_NUMBER;

    mat.rows = rows;
    mat.cols = cols;
    mat.es = malloc(dn * sizeof(int));

    int current = 0;
    char Buffer[MAX_LINE_SIZE];
    rewind(fileptr);
    while(fgets(Buffer, sizeof(Buffer), fileptr))
    {
        char *token = strtok(Buffer, ",\n\r");
        while (token != NULL) {
            float number = atof(token); 
            //printf("%d ", number);
            mat.es[current++] = number;
            token = strtok(NULL, ",\n\r");
        }
        //printf("\n");
    }

    fclose(fileptr);
    return mat;
}

int main()
{
    srand((unsigned int)time(NULL));
    Mat_float test = loadTD(TD);
    //printmat(test, "test", 4);
    //printf("%zu\n", test.cols);
    Mat_float golden_mat = mat_alloc(float, 10, 1);
    Mat_float ans_col = ans_set(test, 3);
    printf("col: %zu, rows: %zu\n", ans_col.cols, ans_col.rows);
    onthot(golden_mat, ans_col);
    Mat_float mse = mat_alloc(float, 10, 1);

#if 1
    size_t array[] = {28*28, 20, 20, 10};
    
    NN my_network = nn_alloc(array, ARRAY_LEN(array));
    NN output = nn_alloc(array, ARRAY_LEN(array));
    NN_train g = train_alloc(array, ARRAY_LEN(array));
    nn_initial(my_network);

    trainsoftmax(my_network, g, test, 100000, 0.000000005);

    ans_col = ans_set(test, 8);
    onthot(golden_mat, ans_col);

    forwardrelusoftmax(my_network, ans_col);
    printmat(golden_mat, "gloden", 4); 
    printmat(NN_OUTPUT(my_network), "result", 4); 
    printf("cost: %f\n", total_cost(my_network, golden_mat));
    
    #endif
    
    return 0;
}