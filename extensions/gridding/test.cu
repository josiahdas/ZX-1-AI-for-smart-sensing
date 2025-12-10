__global__ void test(){}
int main() {
    test<<<1,1>>>();
    return 0;
}
