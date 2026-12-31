/* STM32F407VG：1 MB Flash，SRAM1+SRAM2 共 128 KB（0x20000000）。
 * 不使用 64 KB CCM：Renode 的 stm32f4.repl 未映射该区域。 */
ENTRY(Reset_Handler)

_Min_Heap_Size  = 0x0;     /* 不使用堆：TFLM 只用静态 arena */
_Min_Stack_Size = 0x2000;  /* 8 KB 栈 */

MEMORY
{
  FLASH     (rx)  : ORIGIN = 0x08000000, LENGTH = 896K   /* Sectors 0..10: 代码、模型与自测向量 */
  FLASH_CAL (rx)  : ORIGIN = 0x080E0000, LENGTH = 128K   /* Sector 11: 掉电持久化按设备校准槽 */
  RAM       (rwx) : ORIGIN = 0x20000000, LENGTH = 128K
}

__flash_cal_start = ORIGIN(FLASH_CAL);
__flash_cal_size  = LENGTH(FLASH_CAL);
_estack       = ORIGIN(RAM) + LENGTH(RAM);
__stack_end   = _estack;
__stack_size  = _Min_Stack_Size;
__stack_start = _estack - _Min_Stack_Size;

SECTIONS
{
  .isr_vector :
  {
    . = ALIGN(4);
    KEEP(*(.isr_vector))
    . = ALIGN(4);
  } > FLASH

  .text :
  {
    . = ALIGN(4);
    *(.text) *(.text*)
    *(.glue_7) *(.glue_7t) *(.eh_frame)
    KEEP(*(.init)) KEEP(*(.fini))
    . = ALIGN(4);
    _etext = .;
  } > FLASH

  .rodata :
  {
    . = ALIGN(4);
    *(.rodata) *(.rodata*)
    . = ALIGN(4);
  } > FLASH

  .ARM.extab : { *(.ARM.extab* .gnu.linkonce.armextab.*) } > FLASH
  .ARM : { __exidx_start = .; *(.ARM.exidx*) __exidx_end = .; } > FLASH

  .preinit_array : { PROVIDE_HIDDEN(__preinit_array_start = .); KEEP(*(.preinit_array*)) PROVIDE_HIDDEN(__preinit_array_end = .); } > FLASH
  .init_array : { PROVIDE_HIDDEN(__init_array_start = .); KEEP(*(SORT(.init_array.*))) KEEP(*(.init_array*)) PROVIDE_HIDDEN(__init_array_end = .); } > FLASH
  .fini_array : { PROVIDE_HIDDEN(__fini_array_start = .); KEEP(*(SORT(.fini_array.*))) KEEP(*(.fini_array*)) PROVIDE_HIDDEN(__fini_array_end = .); } > FLASH

  _sidata = LOADADDR(.data);

  .data :
  {
    . = ALIGN(4);
    _sdata = .;
    *(.data) *(.data*)
    . = ALIGN(4);
    _edata = .;
  } > RAM AT> FLASH

  .bss (NOLOAD) :
  {
    . = ALIGN(4);
    _sbss = .;
    __bss_start__ = _sbss;
    *(.bss) *(.bss*) *(COMMON)
    . = ALIGN(4);
    _ebss = .;
    __bss_end__ = _ebss;
  } > RAM

  ._user_heap_stack (NOLOAD) :
  {
    . = ALIGN(8);
    PROVIDE(end = .);
    PROVIDE(_end = .);
    . = . + _Min_Heap_Size;
    . = . + _Min_Stack_Size;
    . = ALIGN(8);
  } > RAM

  .ARM.attributes 0 : { *(.ARM.attributes) }
}
