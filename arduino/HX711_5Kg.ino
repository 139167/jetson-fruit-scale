#include "HX711.h"
void setup() {
  Init_Hx711();
  Serial.begin(9600);
  delay(3000);
  Get_Maopi();
}
void loop() {
  Serial.println(Get_Weight());
  delay(250);
}
