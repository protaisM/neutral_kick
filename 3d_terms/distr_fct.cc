#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

double normalised_centered_maxwellian_3D(double v_x, double v_y, double v_z) {
  double norm_sq = v_x * v_x + v_y * v_y + v_z * v_z;
  return std::exp(-0.5 * norm_sq) / std::pow(sqrt(2 * M_PI), 3);
}

double normalised_drifting_maxwellian_3D(double v_x, double v_y, double v_z) {
  double norm_sq = v_x * v_x + v_y * v_y + (v_z - 1) * (v_z - 1);
  return std::exp(-0.5 * norm_sq) / std::pow(sqrt(2 * M_PI), 3);
}

template <std::size_t Size>
void serialize(std::array<double, Size> stored_array, std::string filename) {
  std::ofstream out(filename.append(".bin"), std::ios::binary);
  out.write(reinterpret_cast<char *>(stored_array.data()),
            stored_array.size() * sizeof(double));
  out.close();
}

template <std::size_t Number_Points, std::size_t V_max>
std::array<double, Number_Points> linspace() {
  static_assert(Number_Points > 1, "A dimension cannot have only one point");
  std::array<double, Number_Points> arr_result;
  double v_step = 2 * (double)V_max / (double)(Number_Points - 1);
  for (unsigned int i = 0; i < Number_Points; i++) {
    arr_result[i] = -(double)V_max + i * v_step;
  }
  return arr_result;
}

template <std::size_t Number_Points>
using DistrFct =
    std::array<std::array<std::array<double, Number_Points>, Number_Points>,
               Number_Points>;

template <std::size_t Number_Points>
DistrFct<Number_Points>
fill_maxwellian(std::array<double, Number_Points> dimension) {
  DistrFct<Number_Points> result;
  for (unsigned int i = 0; i < Number_Points; i++) {
    for (unsigned int j = 0; j < Number_Points; j++) {
      for (unsigned int k = 0; k < Number_Points; k++) {
        result[i][j][k] = normalised_centered_maxwellian_3D(
            dimension[i], dimension[j], dimension[k]);
      }
    }
  }
  return result;
}

template <std::size_t Number_Points>
DistrFct<Number_Points>
fill_dmaxwellian(std::array<double, Number_Points> dimension) {
  DistrFct<Number_Points> result;
  for (unsigned int i = 0; i < Number_Points; i++) {
    for (unsigned int j = 0; j < Number_Points; j++) {
      for (unsigned int k = 0; k < Number_Points; k++) {
        result[i][j][k] = normalised_drifting_maxwellian_3D(
            dimension[i], dimension[j], dimension[k]);
      }
    }
  }
  return result;
}

template <std::size_t Number_Points>
double integrate(std::array<double, Number_Points> function,
                 std::array<double, Number_Points> v_arr) {
  double integral = 0;
  for (unsigned int i = 1; i < Number_Points; i++) {
    double h = v_arr[i] - v_arr[i - 1];
    integral += h * (function[i] + function[i - 1]) / 2;
  }
  return integral;
}

template <std::size_t Number_Points>
std::array<double, Number_Points * Number_Points * Number_Points>
flatten(DistrFct<Number_Points> to_flatten) {
  std::array<double, Number_Points * Number_Points * Number_Points> flattened;
  // flatten
  for (unsigned int i = 0; i < Number_Points; i++) {
    for (unsigned int j = 0; j < Number_Points; j++) {
      for (unsigned int k = 0; k < Number_Points; k++) {
        flattened[i * Number_Points * Number_Points + j * Number_Points + k] =
            to_flatten[i][j][k];
      }
    }
  }
  return flattened;
}

template <std::size_t Number_Points>
double compute_CX_source(DistrFct<Number_Points> f_i,
                         std::array<double, Number_Points> v_arr, double v_i,
                         double v_j, double v_k) {
  std::array<double, Number_Points> integrand_vi;
  std::array<double, Number_Points> integrand_vj;
  std::array<double, Number_Points> integrand_vk;
  double norm;
  for (unsigned int i = 0; i < Number_Points; i++) {
    for (unsigned int j = 0; j < Number_Points; j++) {
      for (unsigned int k = 0; k < Number_Points; k++) {
        norm = std::sqrt((v_arr[i] - v_i) * (v_arr[i] - v_i) +
                         (v_arr[j] - v_j) * (v_arr[j] - v_j) +
                         (v_arr[k] - v_k) * (v_arr[k] - v_k));
        integrand_vk[k] = norm * f_i[i][j][k];
      }
      integrand_vj[j] = integrate(integrand_vk, v_arr);
    }
    integrand_vi[i] = integrate(integrand_vj, v_arr);
  }
  double result = integrate(integrand_vi, v_arr);
  return result;
}

template <std::size_t Number_Points>
DistrFct<Number_Points> operator-(DistrFct<Number_Points> const &f,
                                  DistrFct<Number_Points> const &g) {
  DistrFct<Number_Points> result;
  for (unsigned int i = 0; i < Number_Points; i++) {
    for (unsigned int j = 0; j < Number_Points; j++) {
      for (unsigned int k = 0; k < Number_Points; k++) {
        result[i][j][k] = f[i][j][k] - g[i][j][k];
      }
    }
  }
  return result;
}

template <std::size_t Number_Points>
DistrFct<Number_Points> operator+(DistrFct<Number_Points> const &f,
                                  DistrFct<Number_Points> const &g) {
  DistrFct<Number_Points> result;
  for (unsigned int i = 0; i < Number_Points; i++) {
    for (unsigned int j = 0; j < Number_Points; j++) {
      for (unsigned int k = 0; k < Number_Points; k++) {
        result[i][j][k] = f[i][j][k] + g[i][j][k];
      }
    }
  }
  return result;
}

int main() {

  constexpr std::size_t N_pt_v = 5;
  constexpr std::size_t v_max = 4;

  std::array<double, N_pt_v> v_arr = linspace<N_pt_v, v_max>();
  DistrFct<N_pt_v> f_i = fill_maxwellian(v_arr);
  DistrFct<N_pt_v> f_N = fill_dmaxwellian(v_arr);

  const clock_t begin_time = clock();
  DistrFct<N_pt_v> CX_source;
  for (std::size_t i = 0; i < N_pt_v; i++) {
    for (std::size_t j = 0; j < N_pt_v; j++) {
      for (std::size_t k = 0; k < N_pt_v; k++) {
        CX_source[i][j][k] =
            f_N[i][j][k] *
            compute_CX_source(f_i, v_arr, v_arr[i], v_arr[j], v_arr[k]);
      }
    }
  }
  DistrFct<N_pt_v> CX_sink;
  for (std::size_t i = 0; i < N_pt_v; i++) {
    for (std::size_t j = 0; j < N_pt_v; j++) {
      for (std::size_t k = 0; k < N_pt_v; k++) {
        CX_sink[i][j][k] =
            f_i[i][j][k] *
            compute_CX_source(f_N, v_arr, v_arr[i], v_arr[j], v_arr[k]);
      }
    }
  }
  DistrFct<N_pt_v> CX_term = CX_source - CX_sink;

  std::cout << "Term computed in "
            << float(clock() - begin_time) / CLOCKS_PER_SEC << " seconds"
            << std::endl;

  serialize(flatten(CX_term), "CX_source");
  serialize(flatten(f_i), "f_i");
  serialize(flatten(f_N), "f_N");
  serialize(v_arr, "v_arr");

  // test of integration
  std::array<double, 500> x_arr = linspace<500, 3>();
  std::array<double, 500> function_x;
  for (unsigned int i = 0; i < 500; i++) {
    // x^2-1 has integral x^3/3 - x
    function_x[i] = x_arr[i] * x_arr[i] - 1;
  }
  std::cout << "Analytic value: 12\n"
            << "Approximate value: " << integrate(function_x, x_arr)
            << std::endl;

  return 0;
}
